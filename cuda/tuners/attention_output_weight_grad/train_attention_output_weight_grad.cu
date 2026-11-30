// train_attention_output_weight_grad.cu — attention_output_weight_grad_8bit's tuner program: the best setting of the kernel for one shape, its model and the GPU
// in turns. Round 0 times the kernel file's setting and random ones; each round after trains the model (model_attention_output_weight_grad.cuh)
// on everything timed at this shape, scores every setting not yet timed, and times the best predicted and a few random
// with the kernel's collector, until rounds find nothing faster; then prints the fastest timed as the kernel file's
// #defines. Built and run from the repo's root on an H100 or H200:
//
//     nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a cuda/tuners/attention_output_weight_grad/train_attention_output_weight_grad.cu -o bin/train_attention_output_weight_grad
//     ./bin/train_attention_output_weight_grad search --tokens 16384 --width 1536      # cuda/tuners/attention_output_weight_grad/search_16384_1536.csv, model.bin
//     ./bin/train_attention_output_weight_grad search --tokens 16384 --width 1536 --unlimited    # until every setting is timed
//     ./bin/train_attention_output_weight_grad dictionary                             # cuda/tuners/attention_output_weight_grad/dictionary.json written again

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>                     // istreambuf_iterator: the dictionary's file whole
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "model_attention_output_weight_grad.cuh"
#include "space_attention_output_weight_grad.cuh"

#define TUNER_FILE_MAGIC 0x524E5554     // "TUNR": a saved tuner
#define TUNER_FILE_VERSION 3             // 3: a model a kernel, its dictionary's fields and (value, id) pairs
#define TUNER_TOP_SHARE 0.1             // the timed settings' best tenth: half of each step's list comes from it
#define TUNER_WARMUP_SHARE 0.05         // the learning rates' warmup: this share of the steps, then a cosine to 0
#define TUNER_THREADS_FIELD TUNER_SETTING_FIELDS         // a dictionary field past the setting's: threads a block


// ── the timings ───────────────────────────────────────────────────────────────

/// One collector line: a setting of a product at a size on a GPU, its time, its roofline and label.
struct TimedRun {
    std::string gpu;
    int sms;
    double peak_bf16_tflops, peak_gigabytes, l2_megabytes;
    int product_index, tokens, width;
    double rows, columns, sum_length;
    TunerSetting setting;
    int threads;                        // a block's: (1 + row_groups) x 128
    int blocks_at_once;                 // the compiled setting's blocks the GPU runs at once (its occupancy)
    int launched_blocks;                // the blocks the launch runs
    double milliseconds, roofline_milliseconds;
    double ratio = 0.0;                 // its time over the reference's timed around it (the default's); 0: no reference
    double label;                       // -log(ratio) with a reference (0 at the default, more is faster); else log(roofline / milliseconds)
    int group;                          // one product at one size on one GPU
};

// the numbers the model reads (a dictionary's "numeric"), in raw_numbers' order: the same for every kernel
static const char* const TUNER_NUMERIC_NAMES[TUNER_NUMERIC_FIELDS] = {
    "log_rows", "log_columns", "log_sum", "sms", "log_peak_tflops", "log_gigabytes_per_second", "l2_megabytes", "log_blocks_at_once",
    "log_launched_blocks", "log_squares", "waves", "last_wave_fill", "log_steps", "shared_kilobytes", "log_roofline_milliseconds",
    "memory_share"};

/// A kernel's dictionary: the fields it varies (its tokens, in order), each one's values and the id the model gives
/// each (0: a value it never saw).
struct TunerVocabulary {
    int product_index = -1;                                   // the kernel, in TUNER_PRODUCTS
    std::vector<int> fields_list;                             // each a TunerSettingField, or TUNER_THREADS_FIELD
    std::vector<std::vector<std::pair<int, int>>> ids_list;   // each field's (value, id)

    /// Gives a field's name: TUNER_SETTING_NAMES' or "threads".
    ///
    ///   field_val   a TunerSettingField or TUNER_THREADS_FIELD
    static const char* name_of(int field_val) { return field_val == TUNER_THREADS_FIELD ? "threads" : TUNER_SETTING_NAMES[field_val]; }
    /// Gives a field's value in a setting.
    ///
    ///   field_val   a TunerSettingField or TUNER_THREADS_FIELD
    ///   setting     the setting
    static int value_of(int field_val, const TunerSetting& setting) {
        return field_val == TUNER_THREADS_FIELD ? tuner_threads(setting) : setting[field_val];
    }
    /// Gives a value's id at a token, 0 if the dictionary has none.
    ///
    ///   position_val, value_val   the token (fields_list's order) and its value
    int index_of(int position_val, int value_val) const {
        for (const std::pair<int, int>& entry_val : ids_list[position_val])
            if (entry_val.first == value_val) return entry_val.second;
        return 0;
    }
    /// Gives a token's largest id: its embedding rows, less the unseen 0.
    ///
    ///   position_val   the token
    int largest_id(int position_val) const {
        int largest_val = 0;
        for (const std::pair<int, int>& entry_val : ids_list[position_val]) largest_val = std::max(largest_val, entry_val.second);
        return largest_val;
    }
};

/// The numbers' scales: each feature's mean and spread on the training lines.
struct TunerScales {
    double mean_list[TUNER_NUMERIC_FIELDS], deviation_list[TUNER_NUMERIC_FIELDS];
};

/// Stops with a message.
///
///   message_ptr   what went wrong
[[noreturn]] static void stop(const char* message_ptr) {
    fprintf(stderr, "error: %s\n", message_ptr);
    exit(EXIT_FAILURE);
}

/// Reads the collectors' CSV files into timed runs, each with its roofline, label and group.
///
///   paths_list   the files
static std::vector<TimedRun> read_runs(const std::vector<std::string>& paths_list) {
    // Columns by the header's names: gpu, sms, peak_bf16_tflops, peak_gigabytes_per_second, l2_megabytes, product,
    // tokens, width, rows, columns, sum_length, the 10 setting fields, milliseconds.
    std::vector<TimedRun> runs_list;
    std::map<std::string, int> groups_map;
    for (const std::string& path_val : paths_list) {
        std::ifstream csv_file(path_val);
        if (!csv_file) stop(("cannot read " + path_val).c_str());
        std::string line_val;
        std::getline(csv_file, line_val);
        std::map<std::string, int> column_map;
        {
            std::stringstream header_stream(line_val);
            std::string name_val;
            for (int column_index_val = 0; std::getline(header_stream, name_val, ','); column_index_val++) {
                while (!name_val.empty() && (name_val.back() == '\r' || name_val.back() == ' ')) name_val.pop_back();
                column_map[name_val] = column_index_val;
            }
        }
        auto column_of = [&](const std::string& name_val) {
            auto found_val = column_map.find(name_val);
            if (found_val == column_map.end()) stop((path_val + " has no column " + name_val).c_str());
            return found_val->second;
        };
        while (std::getline(csv_file, line_val)) {
            if (!line_val.empty() && line_val.back() == '\r') line_val.pop_back();
            if (line_val.empty()) continue;
            std::vector<std::string> cells_list;
            std::stringstream line_stream(line_val);
            std::string cell_val;
            while (std::getline(line_stream, cell_val, ',')) cells_list.push_back(cell_val);
            if ((int)cells_list.size() < (int)column_map.size()) continue;      // a line cut short: a run stopped
            TimedRun run_val;
            run_val.gpu = cells_list[column_of("gpu")];
            run_val.sms = atoi(cells_list[column_of("sms")].c_str());
            run_val.peak_bf16_tflops = atof(cells_list[column_of("peak_bf16_tflops")].c_str());
            run_val.peak_gigabytes = atof(cells_list[column_of("peak_gigabytes_per_second")].c_str());
            run_val.l2_megabytes = atof(cells_list[column_of("l2_megabytes")].c_str());
            run_val.product_index = tuner_product_index(cells_list[column_of("product")]);
            if (run_val.product_index < 0) continue;
            run_val.tokens = atoi(cells_list[column_of("tokens")].c_str());
            run_val.width = atoi(cells_list[column_of("width")].c_str());
            run_val.rows = atof(cells_list[column_of("rows")].c_str());
            run_val.columns = atof(cells_list[column_of("columns")].c_str());
            run_val.sum_length = atof(cells_list[column_of("sum_length")].c_str());
            for (int field_val = 0; field_val < TUNER_SETTING_FIELDS; field_val++)
                run_val.setting[field_val] = atoi(cells_list[column_of(TUNER_SETTING_NAMES[field_val])].c_str());
            run_val.threads = atoi(cells_list[column_of("threads")].c_str());
            run_val.blocks_at_once = atoi(cells_list[column_of("blocks_at_once")].c_str());
            run_val.launched_blocks = atoi(cells_list[column_of("launched_blocks")].c_str());
            run_val.milliseconds = atof(cells_list[column_of("milliseconds")].c_str());
            if (!(run_val.milliseconds > 0.0)) continue;
            run_val.roofline_milliseconds = tuner_roofline_milliseconds(run_val.product_index, run_val.rows, run_val.columns,
                                                                        run_val.sum_length, run_val.peak_bf16_tflops, run_val.peak_gigabytes);
            run_val.label = std::log(run_val.roofline_milliseconds / run_val.milliseconds);
            auto ratio_column_val = column_map.find("ratio");              // a reference's run: the label is the speed against it
            if (ratio_column_val != column_map.end()) run_val.ratio = atof(cells_list[ratio_column_val->second].c_str());
            if (run_val.ratio > 0.0) run_val.label = -std::log(run_val.ratio);
            std::string group_key_val = run_val.gpu + "|" + TUNER_PRODUCTS[run_val.product_index].name + "|" +
                                        std::to_string(run_val.tokens) + "|" + std::to_string(run_val.width);
            auto inserted_val = groups_map.emplace(group_key_val, (int)groups_map.size());
            run_val.group = inserted_val.first->second;
            runs_list.push_back(run_val);
        }
    }
    return runs_list;
}

// ── the inputs ────────────────────────────────────────────────────────────────

/// A JSON value: what the dictionary's file needs (objects, arrays, strings, numbers).
struct JsonValue {
    enum Type { OBJECT, ARRAY, STRING, NUMBER, OTHER } type = OTHER;
    std::string text;                                        // a string's
    double number = 0.0;                                     // a number's
    std::vector<std::pair<std::string, JsonValue>> members;  // an object's, in the file's order
    std::vector<JsonValue> items;                            // an array's

    /// Gives an object's member, stopping if there is none.
    ///
    ///   name   the member's key
    const JsonValue& at(const std::string& name) const {
        for (const std::pair<std::string, JsonValue>& member_val : members)
            if (member_val.first == name) return member_val.second;
        fprintf(stderr, "error: the dictionary has no \"%s\"\n", name.c_str());
        exit(EXIT_FAILURE);
    }
};

/// Reads one JSON value at position_val (moved past it): an object, array, string, number, true, false or null.
///
///   text_val       the whole file
///   position_val   where the value starts (spaces before it skipped): moved past it
static JsonValue read_json(const std::string& text_val, size_t& position_val) {
    auto skip_spaces = [&] { while (position_val < text_val.size() && isspace((unsigned char)text_val[position_val])) position_val++; };
    auto read_string = [&] {
        std::string string_val;
        for (position_val++; position_val < text_val.size() && text_val[position_val] != '"'; position_val++) {
            if (text_val[position_val] == '\\' && position_val + 1 < text_val.size()) position_val++;   // an escaped character as it is
            string_val += text_val[position_val];
        }
        position_val++;                                      // the closing quote
        return string_val;
    };
    skip_spaces();
    if (position_val >= text_val.size()) stop("the dictionary ends early");
    JsonValue value_val;
    char first_val = text_val[position_val];
    if (first_val == '{' || first_val == '[') {
        bool object_val = first_val == '{';
        value_val.type = object_val ? JsonValue::OBJECT : JsonValue::ARRAY;
        position_val++;
        for (skip_spaces(); position_val < text_val.size() && text_val[position_val] != (object_val ? '}' : ']'); skip_spaces()) {
            if (object_val) {
                std::string key_val = read_string();
                skip_spaces();
                if (position_val >= text_val.size() || text_val[position_val] != ':') stop("the dictionary has a key without ':'");
                position_val++;
                value_val.members.emplace_back(key_val, read_json(text_val, position_val));
            } else value_val.items.push_back(read_json(text_val, position_val));
            skip_spaces();
            if (position_val < text_val.size() && text_val[position_val] == ',') position_val++;
        }
        position_val++;                                      // the closing bracket
    } else if (first_val == '"') {
        value_val.type = JsonValue::STRING;
        value_val.text = read_string();
    } else if (first_val == '-' || isdigit((unsigned char)first_val)) {
        value_val.type = JsonValue::NUMBER;
        char* end_ptr = nullptr;
        value_val.number = strtod(text_val.c_str() + position_val, &end_ptr);
        position_val = end_ptr - text_val.c_str();
    } else {
        while (position_val < text_val.size() && isalpha((unsigned char)text_val[position_val])) position_val++;   // true, false, null
    }
    return value_val;
}

/// Gives a field by its name: a TunerSettingField, TUNER_THREADS_FIELD, or -1.
///
///   name_val   "row_groups", ..., "threads"
static int dictionary_field(const std::string& name_val) {
    for (int field_val = 0; field_val <= TUNER_THREADS_FIELD; field_val++)
        if (name_val == TunerVocabulary::name_of(field_val)) return field_val;
    return -1;
}

/// Gives the fields a kernel varies, in TUNER_SETTING_NAMES' order then threads, and each one's values, smallest first.
///
///   product_index         in TUNER_PRODUCTS
///   values_list_ptr       written: each field's values
static std::vector<int> varied_fields(int product_index, std::vector<std::vector<int>>* values_list_ptr) {
    // A field all the kernel's settings give one value (pingpong outside mlp_up, the split store outside the
    // weight_grads) tells the model nothing: no token.
    std::vector<std::set<int>> values_sets(TUNER_THREADS_FIELD + 1);
    for (const TunerSetting& setting_val : tuner_all_settings(product_index))
        for (int field_val = 0; field_val <= TUNER_THREADS_FIELD; field_val++)
            values_sets[field_val].insert(TunerVocabulary::value_of(field_val, setting_val));
    std::vector<int> fields_list;
    values_list_ptr->clear();
    for (int field_val = 0; field_val <= TUNER_THREADS_FIELD; field_val++)
        if (values_sets[field_val].size() > 1) {
            fields_list.push_back(field_val);
            values_list_ptr->push_back(std::vector<int>(values_sets[field_val].begin(), values_sets[field_val].end()));
        }
    return fields_list;
}

/// Reads a kernel's dictionary from its JSON file: its fields (the model's tokens, in order), their values and ids.
///
///   path_val        the file
///   product_index   the kernel it must be for
static TunerVocabulary read_dictionary(const std::string& path_val, int product_index) {
    // {"product": "qkv", "categorical": [{"field": "row_groups", "ids": {"1": 1, "2": 2}}, ...], "numeric": [...]}: the
    // fields any of the setting's and threads, each once; the ids 1 and up; the numbers the model's, in its order
    std::ifstream dictionary_file(path_val);
    if (!dictionary_file) stop(("cannot read the dictionary " + path_val + " (its train_<product> dictionary writes it)").c_str());
    std::string text_val((std::istreambuf_iterator<char>(dictionary_file)), std::istreambuf_iterator<char>());
    size_t position_val = 0;
    JsonValue root_val = read_json(text_val, position_val);
    if (root_val.at("product").text != TUNER_PRODUCTS[product_index].name)
        stop((path_val + " is " + root_val.at("product").text + "'s dictionary, not " + TUNER_PRODUCTS[product_index].name + "'s").c_str());
    const JsonValue& numeric_val = root_val.at("numeric");
    if (numeric_val.items.size() != TUNER_NUMERIC_FIELDS) stop((path_val + ": the model reads " + std::to_string(TUNER_NUMERIC_FIELDS) + " numbers").c_str());
    for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++)
        if (numeric_val.items[n].text != TUNER_NUMERIC_NAMES[n])
            stop((path_val + ": number " + std::to_string(n) + " must be " + TUNER_NUMERIC_NAMES[n]).c_str());
    TunerVocabulary vocabulary;
    vocabulary.product_index = product_index;
    for (const JsonValue& entry_val : root_val.at("categorical").items) {
        int field_val = dictionary_field(entry_val.at("field").text);
        if (field_val < 0 || std::find(vocabulary.fields_list.begin(), vocabulary.fields_list.end(), field_val) != vocabulary.fields_list.end())
            stop((path_val + ": \"" + entry_val.at("field").text + "\" is not a setting field (or comes twice)").c_str());
        vocabulary.fields_list.push_back(field_val);
        vocabulary.ids_list.emplace_back();
        for (const std::pair<std::string, JsonValue>& id_val : entry_val.at("ids").members) {
            if (id_val.second.number < 1) stop((path_val + ": " + entry_val.at("field").text + "'s ids start at 1").c_str());
            vocabulary.ids_list.back().push_back({atoi(id_val.first.c_str()), (int)id_val.second.number});
        }
    }
    return vocabulary;
}

/// Writes a kernel's dictionary as JSON from space_attention_output_weight_grad.cuh: each field it varies, its values smallest first, ids 1
/// and up.
///
///   path_val        the file
///   product_index   in TUNER_PRODUCTS
static void write_dictionary(const std::string& path_val, int product_index) {
    std::vector<std::vector<int>> values_list;
    std::vector<int> fields_list = varied_fields(product_index, &values_list);
    FILE* dictionary_file_ptr = fopen(path_val.c_str(), "w");
    if (dictionary_file_ptr == nullptr) stop(("cannot write " + path_val).c_str());
    fprintf(dictionary_file_ptr, "{\n  \"about\": \"%s's tuner's dictionary: each field the kernel's settings vary (the model's tokens, in "
                                 "order), its values and the id the model gives each (0: a value it never saw), then the numbers it reads. "
                                 "train_<product> train reads it; train_<product> dictionary writes it from cuda/tuners/attention_output_weight_grad/space_attention_output_weight_grad.cuh.\",\n  \"product\": \"%s\",\n"
                                 "  \"categorical\": [\n", TUNER_PRODUCTS[product_index].name, TUNER_PRODUCTS[product_index].name);
    for (size_t position_val = 0; position_val < fields_list.size(); position_val++) {
        fprintf(dictionary_file_ptr, "    {\"field\": \"%s\", \"ids\": {", TunerVocabulary::name_of(fields_list[position_val]));
        for (size_t i = 0; i < values_list[position_val].size(); i++)
            fprintf(dictionary_file_ptr, "%s\"%d\": %zu", i ? ", " : "", values_list[position_val][i], i + 1);
        fprintf(dictionary_file_ptr, "}}%s\n", position_val + 1 < fields_list.size() ? "," : "");
    }
    fprintf(dictionary_file_ptr, "  ],\n  \"numeric\": [");
    for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++) fprintf(dictionary_file_ptr, "%s\"%s\"", n ? ", " : "", TUNER_NUMERIC_NAMES[n]);
    fprintf(dictionary_file_ptr, "]\n}\n");
    fclose(dictionary_file_ptr);
}

/// Writes one line's raw numbers: the size, the GPU, the heuristic, the roofline.
///
///   numbers_ptr   TUNER_NUMERIC_FIELDS: written
///   run_val       the line
static void raw_numbers(double* numbers_ptr, const TimedRun& run_val) {
    TunerAnalytic analytic_val = tuner_analytic(run_val.rows, run_val.columns, run_val.sum_length, run_val.setting, run_val.launched_blocks);
    double compute_milliseconds_val = 1e3 * 2.0 * run_val.rows * run_val.columns * run_val.sum_length / (2.0 * run_val.peak_bf16_tflops * 1e12);
    double values_list[TUNER_NUMERIC_FIELDS] = {
        analytic_val.log_rows, analytic_val.log_columns, analytic_val.log_sum, (double)run_val.sms, std::log2(run_val.peak_bf16_tflops),
        std::log2(run_val.peak_gigabytes), run_val.l2_megabytes, std::log2(std::max(run_val.blocks_at_once, 1)),
        std::log2(std::max(run_val.launched_blocks, 1)), analytic_val.log_squares, analytic_val.waves, analytic_val.last_wave_fill,
        analytic_val.log_steps, analytic_val.shared_kilobytes, std::log2(run_val.roofline_milliseconds),
        1.0 - compute_milliseconds_val / run_val.roofline_milliseconds};                // 0: bound by the tensor cores
    std::copy(values_list, values_list + TUNER_NUMERIC_FIELDS, numbers_ptr);
}

/// Gives the scales of the lines' numbers: each one's mean and spread.
///
///   runs   the training lines
static TunerScales make_scales(const std::vector<TimedRun>& runs) {
    TunerScales scales = {};
    std::vector<double> sums_list(TUNER_NUMERIC_FIELDS, 0.0), squares_list(TUNER_NUMERIC_FIELDS, 0.0);
    double numbers_list[TUNER_NUMERIC_FIELDS];
    for (const TimedRun& run_val : runs) {
        raw_numbers(numbers_list, run_val);
        for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++) sums_list[n] += numbers_list[n], squares_list[n] += numbers_list[n] * numbers_list[n];
    }
    for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++) {
        double mean_val = sums_list[n] / std::max<size_t>(runs.size(), 1);
        scales.mean_list[n] = mean_val;
        scales.deviation_list[n] = std::sqrt(std::max(squares_list[n] / std::max<size_t>(runs.size(), 1) - mean_val * mean_val, 0.0)) + 1e-6;
    }
    return scales;
}

/// Writes one line's model inputs: its categorical ids (the dictionary's fields) and scaled numbers.
///
///   categorical_ptr   the dictionary's fields: written
///   numeric_ptr       TUNER_NUMERIC_FIELDS: written
///   run_val           the line
///   vocabulary, scales   the model's
static void encode_line(int* categorical_ptr, float* numeric_ptr, const TimedRun& run_val, const TunerVocabulary& vocabulary,
                        const TunerScales& scales) {
    for (size_t position_val = 0; position_val < vocabulary.fields_list.size(); position_val++)
        categorical_ptr[position_val] = vocabulary.index_of((int)position_val, TunerVocabulary::value_of(vocabulary.fields_list[position_val], run_val.setting));
    double numbers_list[TUNER_NUMERIC_FIELDS];
    raw_numbers(numbers_list, run_val);
    for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++) numeric_ptr[n] = (float)((numbers_list[n] - scales.mean_list[n]) / scales.deviation_list[n]);
}

/// Gives the model's config from its dictionary: each field's embedding rows.
///
///   vocabulary   the kernel's dictionary
static TunerConfig config_of(const TunerVocabulary& vocabulary) {
    TunerConfig config;
    for (size_t position_val = 0; position_val < vocabulary.fields_list.size(); position_val++)
        config.vocabulary_sizes.push_back(vocabulary.largest_id((int)position_val));
    config.check();
    return config;
}

// ── the model's scores ────────────────────────────────────────────────────────

/// Gives the model's score of every line, B at a time (the last batch filled with its first line).
///
///   runs, line_indices   the lines to score
///   params, config       the model's
///   vocabulary, scales   the model's
///   activations          B lines' worth: used
static std::vector<float> scores_of(const std::vector<TimedRun>& runs, const std::vector<int>& line_indices, const TunerParams& params,
                                    const TunerConfig& config, const TunerVocabulary& vocabulary, const TunerScales& scales,
                                    const TunerActivations& activations) {
    size_t B = activations.batch_size;
    size_t C = vocabulary.fields_list.size();
    std::vector<int> categorical_list(B * C);
    std::vector<float> numeric_list(B * TUNER_NUMERIC_FIELDS), batch_scores_list(B), scores_list(line_indices.size());
    for (size_t start_val = 0; start_val < line_indices.size(); start_val += B) {
        for (size_t row_val = 0; row_val < B; row_val++) {
            size_t position_val = start_val + row_val < line_indices.size() ? start_val + row_val : start_val;
            encode_line(&categorical_list[row_val * C], &numeric_list[row_val * TUNER_NUMERIC_FIELDS], runs[line_indices[position_val]],
                        vocabulary, scales);
        }
        activations.categorical.copy_from_cpu(categorical_list.data());
        activations.numeric.copy_from_cpu(numeric_list.data());
        tuner_forward(activations, params, config);
        activations.scores.copy_to_cpu(batch_scores_list.data());
        for (size_t row_val = 0; row_val < B && start_val + row_val < line_indices.size(); row_val++)
            scores_list[start_val + row_val] = batch_scores_list[row_val];
    }
    return scores_list;
}

// ── saving ────────────────────────────────────────────────────────────────────

/// Writes the model: the vocabulary, the scales and every param (the float master).
///
///   path_val     the file
///   vocabulary, scales, optimizer   the model's
static void save_model(const std::string& path_val, const TunerVocabulary& vocabulary, const TunerScales& scales, const TunerOptimizer& optimizer) {
    FILE* model_file_ptr = fopen(path_val.c_str(), "wb");
    if (model_file_ptr == nullptr) stop(("cannot write " + path_val).c_str());
    int header_list[2] = {TUNER_FILE_MAGIC, TUNER_FILE_VERSION};
    fwrite(header_list, sizeof(int), 2, model_file_ptr);
    int fields_count_val = (int)vocabulary.fields_list.size();                   // the dictionary it was trained with
    fwrite(&vocabulary.product_index, sizeof(int), 1, model_file_ptr);
    fwrite(&fields_count_val, sizeof(int), 1, model_file_ptr);
    fwrite(vocabulary.fields_list.data(), sizeof(int), fields_count_val, model_file_ptr);
    for (const std::vector<std::pair<int, int>>& ids : vocabulary.ids_list) {
        int count_val = (int)ids.size();
        fwrite(&count_val, sizeof(int), 1, model_file_ptr);
        for (const std::pair<int, int>& entry_val : ids) {
            int pair_list[2] = {entry_val.first, entry_val.second};
            fwrite(pair_list, sizeof(int), 2, model_file_ptr);
        }
    }
    fwrite(&scales, sizeof(TunerScales), 1, model_file_ptr);
    std::vector<float> master_list = optimizer.master().tolist<float>();
    size_t count_val = master_list.size();
    fwrite(&count_val, sizeof(size_t), 1, model_file_ptr);
    fwrite(master_list.data(), sizeof(float), count_val, model_file_ptr);
    fclose(model_file_ptr);
}

// ── the commands ──────────────────────────────────────────────────────────────

/// The command line's options: --name value, and --data's files.
struct Options {
    std::map<std::string, std::string> values_map;
    std::vector<std::string> data_list;
    std::string text(const char* name, const char* fallback_ptr = nullptr) const {
        auto found_val = values_map.find(name);
        if (found_val != values_map.end()) return found_val->second;
        if (fallback_ptr == nullptr) stop((std::string("--") + name + " is needed").c_str());
        return fallback_ptr;
    }
    double number(const char* name, double fallback_val) const {
        auto found_val = values_map.find(name);
        return found_val != values_map.end() ? atof(found_val->second.c_str()) : fallback_val;
    }
    bool flag(const char* name) const { return values_map.count(name) > 0; }
};

/// Prints a setting of the kernel as its kernel file's #defines: the search's end.
///
///   product_index   the kernel, in TUNER_PRODUCTS
///   best_val        a timed line of the setting (its blocks at once on this GPU)
static void print_defines(int product_index, const TimedRun& best_val) {
    int product_index_val = product_index;
    const TimedRun* best_ptr = &best_val;
    std::string prefix_val = std::string(TUNER_PRODUCTS[product_index_val].name) + "_8BIT_";
    std::transform(prefix_val.begin(), prefix_val.end(), prefix_val.begin(), ::toupper);
    const TunerSetting& s = best_ptr->setting;
    printf("for %s%s_8bit.cuh:\n", TUNER_KERNELS_FOLDER, TUNER_PRODUCTS[product_index_val].name);
    const char* p = prefix_val.c_str();
    printf("#define %sROW_GROUPS %d\n#define %sCOLUMNS %d\n#define %sSTAGES %d\n", p, s[ROW_GROUPS_FIELD], p, s[TILE_COLUMNS_FIELD], p, s[STAGES_FIELD]);
    printf("#define %sBLOCK_ROWS_PER_GROUP %d\n#define %sCLUSTER %d\n", p, s[BLOCK_ROWS_FIELD], p, s[CLUSTER_FIELD]);
    if (s[BLOCKS_FIELD] == TUNER_ONE_A_SQUARE) printf("#define %sBLOCKS %sONE_A_SQUARE\n", p, p);
    else printf("#define %sBLOCKS %d                  // %s\n", p, s[BLOCKS_FIELD] * best_ptr->blocks_at_once,
                s[BLOCKS_FIELD] == 0 ? "as many as fit at once" : "twice as many as fit at once on this GPU");
    printf("#define %sPRODUCER_REGISTERS %d\n#define %sIN_FLIGHT %d\n", p, s[PRODUCER_REGISTERS_FIELD], p, s[IN_FLIGHT_FIELD]);
    if (std::string(TUNER_PRODUCTS[product_index_val].name) == "mlp_up") printf("#define %sPINGPONG %d\n", p, s[PINGPONG_FIELD]);
    printf("#define %sPROMOTION_STEPS %d          // changes the bits a little: check the tests' tolerances\n", p, s[PROMOTION_STEPS_FIELD]);
    if (TUNER_PRODUCTS[product_index_val].kind == WEIGHT_GRAD_KIND)
        printf("#define %sSTAGED_ROWS %d\n#define %sSTAGED_ROW_PADDING %d\n#define %sSPLITS_SUM_THREADS_PER_BLOCK %d\n", p, s[STAGED_ROWS_FIELD],
               p, s[STAGED_ROW_PADDING_FIELD], p, s[SUM_THREADS_FIELD]);
    if (TUNER_PRODUCTS[product_index_val].kind == WEIGHT_GRAD_KIND) {
        if (s[SPLITS_FIELD] == TUNER_STREAM_K) printf("#define %sSPLITS %sSTREAM_K\n", p, p);
        else printf("#define %sSPLITS %d\n", p, s[SPLITS_FIELD]);
    }
}

/// Reads a collector's --occupancy file: each compiled setting's blocks at once on its GPU.
///
///   path_val   the file
static std::map<std::vector<int>, int> read_occupancy(const std::string& path_val) {
    std::ifstream occupancy_file(path_val);
    if (!occupancy_file) stop(("cannot read " + path_val).c_str());
    std::map<std::vector<int>, int> at_once_map;
    std::string line_val;
    std::getline(occupancy_file, line_val);                       // the header: the compiled fields, then blocks_at_once
    while (std::getline(occupancy_file, line_val)) {
        std::stringstream line_stream(line_val);
        std::string cell_val;
        std::vector<int> cells_list;
        while (std::getline(line_stream, cell_val, ',')) cells_list.push_back(atoi(cell_val.c_str()));
        if ((int)cells_list.size() != TUNER_COMPILED_FIELDS + 1) continue;
        at_once_map[std::vector<int>(cells_list.begin(), cells_list.begin() + TUNER_COMPILED_FIELDS)] = cells_list.back();
    }
    return at_once_map;
}

/// Gives every setting of the kernel at one shape as lines to score: the GPU's numbers from gpu_run_val, each compiled
/// setting's blocks at once from at_once_map (missing: one block an SM).
///
///   product_index           the kernel
///   tokens_val, width_val   the shape
///   gpu_run_val             a line timed on the GPU
///   at_once_map             read_occupancy's
///   settings_list           the settings
static std::vector<TimedRun> candidate_runs(int product_index, int tokens_val, int width_val, const TimedRun& gpu_run_val,
                                            const std::map<std::vector<int>, int>& at_once_map,
                                            const std::vector<TunerSetting>& settings_list) {
    const TunerProduct& product_val = TUNER_PRODUCTS[product_index];
    std::vector<TimedRun> runs;
    for (const TunerSetting& setting_val : settings_list) {
        TimedRun run_val = gpu_run_val;
        run_val.product_index = product_index, run_val.tokens = tokens_val, run_val.width = width_val;
        run_val.rows = (double)product_val.rows.at(tokens_val, width_val), run_val.columns = (double)product_val.columns.at(tokens_val, width_val);
        run_val.sum_length = (double)product_val.sum_length.at(tokens_val, width_val);
        run_val.setting = setting_val, run_val.milliseconds = 1.0, run_val.group = 0, run_val.label = 0.0;
        auto found_val = at_once_map.find(std::vector<int>(setting_val.begin(), setting_val.begin() + TUNER_COMPILED_FIELDS));
        run_val.threads = tuner_threads(setting_val);
        run_val.blocks_at_once = found_val != at_once_map.end() ? found_val->second : run_val.sms;
        run_val.launched_blocks = tuner_blocks_launched(run_val.rows, run_val.columns, setting_val, run_val.blocks_at_once);
        run_val.roofline_milliseconds = tuner_roofline_milliseconds(product_index, run_val.rows, run_val.columns, run_val.sum_length,
                                                                    run_val.peak_bf16_tflops, run_val.peak_gigabytes);
        runs.push_back(run_val);
    }
    return runs;
}

/// search: the best setting for one shape, the model and the GPU in turns. First the kernel file's setting is timed
/// --default-runs times; every setting after is timed between two timings of the default in the same collector run and
/// ranked by its ratio to them (the GPU's clock and state cancel); round 0 times it and random ones; each round after trains the model on everything timed at this shape, scores every setting not yet
/// timed, and times the best predicted (and a few random, to explore) with the kernel's collector; until --patience
/// rounds find nothing faster, --rounds are done, or every setting is timed. Then the best few are timed again against the
/// default; prints the winner (or the default, when none is --margin faster) as the kernel file's #defines.
///
///   product_index   the kernel
///   folder_val      its folder: its dictionary.json; the search's files and model.bin written there
///   fields_val      its dictionary's fields
///   options         --tokens, --width (the shape), --collector (./bin/collect_<product>_8bit), --rounds (20), --per-round (16),
///                   --explore (4 of them random), --patience (3), --round-steps (300), --seed, the optimizers' as train's;
///                   --rounds 0 or --patience 0: no limit; --unlimited: both, until every setting is timed;
///                   --default-runs (3): the kernel file's setting's collector runs before round 0; --verify (5), --verify-runs (5),
///                   --margin (0.01): the best by ratio timed again against the default, one wins only that much faster
static void search_command(int product_index, const std::string& folder_val, int fields_val, const Options& options) {
    // 1. the shape, the files, the collector
    std::string name_val = TUNER_PRODUCTS[product_index].name;
    int tokens_val = atoi(options.text("tokens").c_str()), width_val = atoi(options.text("width").c_str());
    std::string shape_val = std::to_string(tokens_val) + "_" + std::to_string(width_val);
    std::string collector_val = options.text("collector", ("./bin/collect_" + name_val + "_8bit").c_str());
    std::string data_path_val = folder_val + "search_" + shape_val + ".csv";            // every setting timed, a line each
    std::string next_path_val = folder_val + "search_" + shape_val + "_next.txt";       // the round's shortlist
    std::string occupancy_path_val = folder_val + "occupancy.csv";
    int rounds_val = (int)options.number("rounds", 20), per_round_val = (int)options.number("per-round", 16);
    int explore_val = (int)options.number("explore", 4), patience_val = (int)options.number("patience", 3);
    int round_steps_val = (int)options.number("round-steps", 300), seed_val = (int)options.number("seed", 0);
    if (options.flag("unlimited")) rounds_val = 0, patience_val = 0;      // 0: no limit; the search stops when every setting is timed
    auto run_collector = [&](const std::string& csv_val, const std::string& last_val) {
        std::string command_val = collector_val + " " + std::to_string(tokens_val) + " " + std::to_string(width_val) + " " + csv_val + " " + last_val;
        printf("    $ %s\n", command_val.c_str());
        fflush(stdout);
        if (system(command_val.c_str()) != 0) stop(("the collector failed: " + command_val).c_str());
    };
    // a shortlist timed into csv_val; with against_default: the kernel file's setting first, the reference each is timed against
    auto time_settings = [&](const std::vector<TunerSetting>& settings_to_time, const std::string& csv_val, bool against_default) {
        FILE* next_file_ptr = fopen(next_path_val.c_str(), "w");
        if (next_file_ptr == nullptr) stop(("cannot write " + next_path_val).c_str());
        std::vector<TunerSetting> lines_to_write = settings_to_time;
        if (against_default) lines_to_write.insert(lines_to_write.begin(), tuner_file_setting(product_index));
        for (const TunerSetting& setting_val : lines_to_write) {
            for (int field_val = 0; field_val < TUNER_SETTING_FIELDS; field_val++) fprintf(next_file_ptr, field_val ? " %d" : "%d", setting_val[field_val]);
            fprintf(next_file_ptr, "\n");
        }
        fclose(next_file_ptr);
        run_collector(csv_val, next_path_val + (against_default ? " --reference" : ""));
    };
    auto measured_lines = [&](const std::string& csv_val) {      // this kernel's lines at this shape in a CSV
        std::vector<TimedRun> measured_list;
        for (const TimedRun& run_val : read_runs({csv_val}))
            if (run_val.product_index == product_index && run_val.tokens == tokens_val && run_val.width == width_val) measured_list.push_back(run_val);
        return measured_list;
    };
    std::remove(data_path_val.c_str());                           // a search starts from nothing timed
    run_collector(occupancy_path_val, "--occupancy");
    std::map<std::vector<int>, int> at_once_map = read_occupancy(occupancy_path_val);
    std::vector<TunerSetting> settings_list = tuner_all_settings(product_index);
    std::mt19937 generator_val(seed_val);

    // 2. the start point: the kernel file's setting, timed default-runs times (a collector run each); their median
    int default_runs_val = std::max(1, (int)options.number("default-runs", 3));
    std::string default_path_val = folder_val + "search_" + shape_val + "_default.csv";
    std::remove(default_path_val.c_str());
    for (int run_index_val = 0; run_index_val < default_runs_val; run_index_val++) time_settings({tuner_file_setting(product_index)}, default_path_val, false);
    std::vector<double> default_times_list;
    for (const TimedRun& run_val : measured_lines(default_path_val)) default_times_list.push_back(run_val.milliseconds);
    if (default_times_list.empty()) stop("the collector timed nothing of the default");
    std::string default_text_val;
    for (double time_val : default_times_list) default_text_val += (default_text_val.empty() ? "" : ", ") + std::to_string(time_val).substr(0, 6);
    std::sort(default_times_list.begin(), default_times_list.end());
    double default_val = default_times_list[default_times_list.size() / 2];
    printf("the default (the kernel file's setting), %zu runs: %s ms; the start point, their median: %.4f ms (spread %.1f%%)\n",
           default_times_list.size(), default_text_val.c_str(), default_val, 100.0 * (default_times_list.back() - default_times_list.front()) / default_val);
    fflush(stdout);

    // 3. round 0: the kernel file's setting, and random ones
    std::vector<TunerSetting> first_list = {tuner_file_setting(product_index)};
    std::vector<int> order_list(settings_list.size());
    std::iota(order_list.begin(), order_list.end(), 0);
    std::shuffle(order_list.begin(), order_list.end(), generator_val);
    for (int index_val : order_list) {
        if ((int)first_list.size() >= per_round_val) break;
        if (std::find(first_list.begin(), first_list.end(), settings_list[index_val]) == first_list.end()) first_list.push_back(settings_list[index_val]);
    }
    printf("%s at %d tokens, width %d: %zu settings; round 0 times the file's and %zu random\n", name_val.c_str(), tokens_val, width_val,
           settings_list.size(), first_list.size() - 1);
    time_settings(first_list, data_path_val, true);

    // 4. the model, its inputs' scales from every setting at the shape (timed or not)
    TunerVocabulary vocabulary = read_dictionary(options.text("dictionary", (folder_val + "dictionary.json").c_str()), product_index);
    if ((int)vocabulary.fields_list.size() != fields_val) stop("the dictionary's fields are not the kernel's model file's: change both together");
    TunerConfig config = config_of(vocabulary);
    TunerOptimizerConfig optimizer_config;
    optimizer_config.learning_rate = (float)options.number("learning-rate", 1e-3);
    optimizer_config.weight_decay = (float)options.number("weight-decay", 0.01);
    optimizer_config.muon.learning_rate = (float)options.number("muon-learning-rate", 0.02);
    optimizer_config.muon.momentum = (float)options.number("muon-momentum", 0.95);
    optimizer_config.muon.weight_decay = (float)options.number("muon-weight-decay", 0.0);
    optimizer_config.muon.newton_schulz_steps = (int)options.number("muon-newton-schulz-steps", 5);
    optimizer_config.muon.match_adamw = options.flag("muon-match-adamw");
    TunerOptimizer optimizer(config, optimizer_config);
    optimizer.initialize(1 + (uint64_t)seed_val);
    const size_t B = 256;                                        // a step's list: settings drawn from the timed ones
    TunerActivations activations(B, config);
    Tensor labels_tensor = Tensor::zeros({B}), losses_tensor = Tensor::zeros({1});
    float temperature_val = (float)options.number("temperature", 0.05), regression_weight_val = (float)options.number("regression-weight", 0.1);
    std::vector<int> categorical_list(B * config.categorical_count());
    std::vector<float> numeric_list(B * TUNER_NUMERIC_FIELDS), labels_list(B);
    std::vector<TimedRun> candidates;
    TunerScales scales = {};
    int step_val = 0, stale_val = 0;
    double best_ratio_val = 1.0;                                 // a round is new when it beats the default, then the best

    // 5. the rounds
    for (int round_val = 1; rounds_val <= 0 || round_val <= rounds_val; round_val++) {
        // what is timed so far; the best; stop when it has not moved for patience rounds
        std::vector<TimedRun> measured_list = measured_lines(data_path_val);
        if (measured_list.empty()) stop("the collector timed nothing");
        std::sort(measured_list.begin(), measured_list.end(), [](const TimedRun& a, const TimedRun& b) { return a.label > b.label; });
        const TimedRun& best_run_val = measured_list.front();         // the lowest ratio to the default around it
        if (best_run_val.ratio < best_ratio_val * 0.999) best_ratio_val = best_run_val.ratio, stale_val = 0;
        else stale_val++;
        printf("round %d: %zu timed, the best %.3fx the default's speed (its time over the default's around it %.4f; %.4f ms)%s\n", round_val,
               measured_list.size(), 1.0 / best_run_val.ratio, best_run_val.ratio, best_run_val.milliseconds, stale_val ? "" : ", new");
        fflush(stdout);
        if (patience_val > 0 && stale_val >= patience_val) break;
        if (candidates.empty()) {
            candidates = candidate_runs(product_index, tokens_val, width_val, measured_list.front(), at_once_map, settings_list);
            scales = make_scales(candidates);
        }
        // train on the timed lines: round_steps steps of B, half from their best tenth; a warmup then a cosine a round
        int top_count_val = std::max(1, (int)(measured_list.size() * TUNER_TOP_SHARE));
        int warmup_val = std::max(1, (int)(TUNER_WARMUP_SHARE * round_steps_val));
        for (int round_step_val = 1; round_step_val <= round_steps_val; round_step_val++) {
            for (size_t row_val = 0; row_val < B; row_val++) {
                const TimedRun& run_val = row_val < B / 2 ? measured_list[generator_val() % top_count_val] : measured_list[generator_val() % measured_list.size()];
                encode_line(&categorical_list[row_val * config.categorical_count()], &numeric_list[row_val * TUNER_NUMERIC_FIELDS], run_val, vocabulary, scales);
                labels_list[row_val] = (float)run_val.label;
            }
            activations.categorical.copy_from_cpu(categorical_list.data());
            activations.numeric.copy_from_cpu(numeric_list.data());
            labels_tensor.copy_from_cpu(labels_list.data());
            optimizer.zero_grads();
            tuner_forward(activations, optimizer.params(), config);
            tuner_ranking_loss_kernel<<<1, TUNER_LOSS_THREADS_PER_BLOCK>>>(losses_tensor.data(), activations.scores_grad.data(), activations.scores.data(),
                                                                         labels_tensor.data(), (int)B, 1, temperature_val, regression_weight_val);
            cudaCheck(cudaGetLastError());
            tuner_backward(optimizer.grads(), activations, optimizer.params(), config);
            float schedule_val = round_step_val <= warmup_val ? (float)round_step_val / warmup_val
                                 : 0.5f * (1.0f + cosf((float)M_PI * (round_step_val - warmup_val) / std::max(1, round_steps_val - warmup_val)));
            optimizer.step(++step_val, schedule_val);
        }
        // the next settings: the best predicted not yet timed (at most TUNER_PER_COMPILED a compiled setting), then random
        std::set<TunerSetting> timed_set;
        for (const TimedRun& run_val : measured_list) timed_set.insert(run_val.setting);
        std::vector<int> lines_list(candidates.size());
        std::iota(lines_list.begin(), lines_list.end(), 0);
        std::vector<float> scores_list = scores_of(candidates, lines_list, optimizer.params(), config, vocabulary, scales, activations);
        std::stable_sort(lines_list.begin(), lines_list.end(), [&](int a, int b) { return scores_list[a] > scores_list[b]; });
        std::vector<TunerSetting> next_list;
        std::map<std::vector<int>, int> per_compiled_map;
        for (int line_val : lines_list) {
            if ((int)next_list.size() >= per_round_val - explore_val) break;
            const TunerSetting& setting_val = candidates[line_val].setting;
            std::vector<int> compiled_val(setting_val.begin(), setting_val.begin() + TUNER_COMPILED_FIELDS);
            if (timed_set.count(setting_val) || per_compiled_map[compiled_val] >= TUNER_PER_COMPILED) continue;
            per_compiled_map[compiled_val]++;
            next_list.push_back(setting_val);
        }
        std::shuffle(order_list.begin(), order_list.end(), generator_val);
        for (int index_val : order_list) {
            if ((int)next_list.size() >= per_round_val) break;
            const TunerSetting& setting_val = settings_list[index_val];
            if (!timed_set.count(setting_val) && std::find(next_list.begin(), next_list.end(), setting_val) == next_list.end()) next_list.push_back(setting_val);
        }
        if (next_list.empty()) break;                            // every setting timed
        time_settings(next_list, data_path_val, true);
    }

    // 6. the model as it ended; the fastest timed against the default; the fastest as the kernel file's #defines
    save_model(folder_val + "model.bin", vocabulary, scales, optimizer);
    printf("\nsaved %smodel.bin; every timed setting in %s, the default's runs in %s\n", folder_val.c_str(), data_path_val.c_str(),
           default_path_val.c_str());

    // 7. the check: the best verify settings by ratio (not the default), timed again verify-runs times against the default
    // (every other run in the reverse order); the lowest mean ratio wins only by margin, else the default stays
    int verify_val = (int)options.number("verify", 5), verify_runs_val = (int)options.number("verify-runs", 5);
    double margin_val = options.number("margin", 0.01);
    std::vector<TimedRun> final_list = measured_lines(data_path_val);
    std::sort(final_list.begin(), final_list.end(), [](const TimedRun& a, const TimedRun& b) { return a.label > b.label; });
    TunerSetting default_setting_val = tuner_file_setting(product_index);
    std::vector<TimedRun> top_list;
    for (const TimedRun& run_val : final_list) {
        if ((int)top_list.size() >= verify_val) break;
        if (run_val.ratio <= 0.0 || run_val.setting == default_setting_val) continue;
        if (std::none_of(top_list.begin(), top_list.end(), [&](const TimedRun& top_val) { return top_val.setting == run_val.setting; }))
            top_list.push_back(run_val);
    }
    std::string verify_path_val = folder_val + "search_" + shape_val + "_verify.csv";
    std::remove(verify_path_val.c_str());
    for (int run_index_val = 0; !top_list.empty() && run_index_val < verify_runs_val; run_index_val++) {
        std::vector<TunerSetting> check_list;
        for (const TimedRun& top_val : top_list) check_list.push_back(top_val.setting);
        if (run_index_val % 2) std::reverse(check_list.begin(), check_list.end());
        time_settings(check_list, verify_path_val, true);
    }
    std::map<TunerSetting, std::pair<double, int>> ratio_sums_map;
    for (const TimedRun& run_val : measured_lines(verify_path_val))
        if (run_val.ratio > 0.0) ratio_sums_map[run_val.setting].first += run_val.ratio, ratio_sums_map[run_val.setting].second++;
    printf("\nthe check: the %zu best, timed again %d times against the default (the mean of its time over the default's around it):\n",
           top_list.size(), verify_runs_val);
    const TimedRun* winner_ptr = nullptr;
    double winner_ratio_val = 1.0;
    for (const TimedRun& top_val : top_list) {
        const std::pair<double, int>& sum_val = ratio_sums_map[top_val.setting];
        if (sum_val.second == 0) continue;
        double mean_val = sum_val.first / sum_val.second;
        std::string setting_text_val;
        for (int field_val = 0; field_val < TUNER_SETTING_FIELDS; field_val++)
            setting_text_val += std::string(field_val ? ", " : "") + TUNER_SETTING_NAMES[field_val] + " " + std::to_string(top_val.setting[field_val]);
        printf("  %.4f  %.3fx the default's speed (in the search %.4f)  %s\n", mean_val, 1.0 / mean_val, top_val.ratio, setting_text_val.c_str());
        if (mean_val < winner_ratio_val) winner_ratio_val = mean_val, winner_ptr = &top_val;
    }
    printf("the default %.4f ms (the median of %zu runs at the start); ", default_val, default_times_list.size());
    if (winner_ptr != nullptr && winner_ratio_val < 1.0 - margin_val) {
        printf("the winner %.3fx its speed, about %.4f ms; %s: %zu settings timed; ", 1.0 / winner_ratio_val, default_val * winner_ratio_val,
               name_val.c_str(), final_list.size());
        print_defines(product_index, *winner_ptr);
    } else {
        printf("none is %.0f%% faster: the default stays; %s: %zu settings timed; ", 100.0 * margin_val, name_val.c_str(), final_list.size());
        print_defines(product_index, measured_lines(default_path_val).front());
    }
}

/// Runs a kernel's tuner program: search or dictionary, for that kernel only; gives the exit code.
///
///   argc, argv        the command line: the command, then --name value ...
///   product_name_ptr  the kernel: its model_<product>.cuh's TUNER_KERNEL
///   folder_ptr        its folder (TUNER_KERNEL_FOLDER): its dictionary.json and model.bin
///   fields_val        its dictionary's fields (TUNER_KERNEL_FIELDS)
inline int tuner_main(int argc, char** argv, const char* product_name_ptr, const char* folder_ptr, int fields_val) {
    int product_index_val = tuner_product_index(product_name_ptr);
    if (product_index_val < 0) stop("the kernel is not space_attention_output_weight_grad.cuh's kernel");
    std::string folder_val = folder_ptr;
    if (argc < 2) {
        fprintf(stderr, "usage: %s search|dictionary --name value ... (see the top of its train_%s.cu)\n", argv[0], product_name_ptr);
        return EXIT_FAILURE;
    }
    // --data takes every file until the next --name; the other names one value each (a flag: none)
    Options options;
    for (int i = 2; i < argc; i++) {
        if (strncmp(argv[i], "--", 2) != 0) stop((std::string("not an option: ") + argv[i]).c_str());
        std::string name_val = argv[i] + 2;
        if (name_val == "data") {
            while (i + 1 < argc && strncmp(argv[i + 1], "--", 2) != 0) options.data_list.push_back(argv[++i]);
            if (!options.data_list.empty()) options.values_map["data"] = options.data_list.front();
        } else if (i + 1 < argc && strncmp(argv[i + 1], "--", 2) != 0) options.values_map[name_val] = argv[++i];
        else options.values_map[name_val] = "1";
    }
    std::string command_val = argv[1];
    if (command_val == "search") search_command(product_index_val, folder_val, fields_val, options);
    else if (command_val == "dictionary") {
        std::string path_val = folder_val + "dictionary.json";
        write_dictionary(path_val, product_index_val);
        printf("wrote %s\n", path_val.c_str());
    } else stop("the command is search or dictionary");
    return 0;
}

int main(int argc, char** argv) { return tuner_main(argc, argv, TUNER_KERNEL, TUNER_KERNEL_FOLDER, TUNER_KERNEL_FIELDS); }
