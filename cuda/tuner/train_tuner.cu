// train_tuner.cu — the tuner: the best setting of each 8-bit product (cuda/kernels/prod/) at each shape of a ladder,
// with as few settings timed as it can, the smallest shape first, one model for every kernel (model.cuh: the target
// kernel a token, the fields it does not have masked) and the GPU in turns. The target is the H100's FP8 peak: each
// setting is timed once, alone, and labelled by the log of its share of that peak. At each shape, each kernel in turn:
// round 0 times the kernel file's setting with random ones (until the model is trained) or with the model's best; each
// round after trains the model on everything timed (every kernel, this shape and the smaller), prints its loss, scores
// every setting of this kernel not yet timed here, and times the best predicted and a few random with the kernel's
// collector, until rounds find nothing faster; then prints the fastest timed as the kernel file's #defines. Built and
// run from the repo's root on an H100:
//
//     nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a cuda/tuner/train_tuner.cu -o bin/train_tuner
//     ./bin/train_tuner search                                  # every kernel, TUNER_DEFAULT_SHAPES the smallest first
//     ./bin/train_tuner search --kernels qkv,mlp_up            # some kernels (space.cuh's TUNER_PRODUCTS names)
//     ./bin/train_tuner search --shapes 4096x1024,16384x1536   # any ladder (<tokens>x<width>), run the smallest first
//     ./bin/train_tuner search --tokens 16384 --width 1536      # one shape
//     ./bin/train_tuner search --unlimited                     # each kernel at each shape until every setting is timed
//     ./bin/train_tuner search --clock-mhz 1395                # the SM clock held (./bin/check_clock): a line timed off it dropped
//     ./bin/train_tuner dictionary                             # cuda/tuner/dictionary.json written again from space.cuh
//
// Written: cuda/tuner/model.bin; cuda/tuner/<product>/occupancy.csv and search_<T>_<W>.csv (every setting timed there).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>                   // each kernel's folder made
#include <fstream>
#include <iterator>                     // istreambuf_iterator: the dictionary's file whole
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>                        // the shapes' order: work, then tokens, then width
#include <vector>
#include "model.cuh"
#include "space.cuh"

#define TUNER_FILE_MAGIC 0x524E5554     // "TUNR": a saved tuner
#define TUNER_FILE_VERSION 4             // 4: one model for every kernel: the dictionary's fields, (value, id) pairs, each kernel's fields
#define TUNER_TOP_SHARE 0.1             // the timed settings' best tenth: half of each step's list comes from it
#define TUNER_WARMUP_SHARE 0.05         // the learning rates' warmup: this share of the steps, then a cosine to 0
#define TUNER_THREADS_FIELD TUNER_SETTING_FIELDS         // a dictionary field past the setting's: threads a block
#define TUNER_KERNEL_FIELD (TUNER_SETTING_FIELDS + 1)    // the dictionary's first field: the target kernel, its index in TUNER_PRODUCTS
// search's ladder, <tokens>x<width>, run the smallest first: from nanochat's d8 width (512) on 512 tokens to its d64 width
// (4,096) on 16 rows of 2,048 (32,768 tokens); every width a multiple of 256; at most 32,768 tokens, so the head's
// {tokens, 32,768} stays under 2^31 values
#define TUNER_DEFAULT_SHAPES "512x512,1024x512,1024x768,2048x768,4096x768,4096x1024,8192x1024,8192x1536,16384x1536," \
                             "16384x2048,32768x2048,32768x3072,32768x4096"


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
    double peak_milliseconds;           // its multiply-adds at the GPU's FP8 peak (twice bfloat16's): the target
    double sm_lowest = 0.0, sm_highest = 0.0;   // the SM clock (MHz) while it was timed; 0: not read (no NVML, an older collector)
    double label;                       // log(peak_milliseconds / milliseconds): the log of its share of the FP8 peak (0 at the peak)
    int group;                          // one product at one size on one GPU
};

/// Gives a product's time at the GPU's FP8 peak, twice its bfloat16 tensor-core peak (an H100 PCIe: 1,639 TFLOP/s).
///
///   rows_val, columns_val, sum_length_val   the product's
///   peak_bf16_tflops_val                    the GPU's bfloat16 tensor-core peak (the collector's column)
static double fp8_peak_milliseconds(double rows_val, double columns_val, double sum_length_val, double peak_bf16_tflops_val) {
    return 1e3 * 2.0 * rows_val * columns_val * sum_length_val / (2.0 * peak_bf16_tflops_val * 1e12);
}

// the numbers the model reads (a dictionary's "numeric"), in raw_numbers' order: the same for every kernel
static const char* const TUNER_NUMERIC_NAMES[TUNER_NUMERIC_FIELDS] = {
    "log_rows", "log_columns", "log_sum", "sms", "log_peak_tflops", "log_gigabytes_per_second", "l2_megabytes", "log_blocks_at_once",
    "log_launched_blocks", "log_squares", "waves", "last_wave_fill", "log_steps", "shared_kilobytes", "log_roofline_milliseconds",
    "memory_share"};

/// The shared dictionary: its fields (the model's tokens, in order: the kernel first), each one's values and the id the
/// model gives each (0: a value it never saw), and the fields each kernel has (the others masked for it).
struct TunerVocabulary {
    std::vector<int> fields_list;                             // TUNER_KERNEL_FIELD, then TunerSettingFields and TUNER_THREADS_FIELD
    std::vector<std::vector<std::pair<int, int>>> ids_list;   // each field's (value, id); the kernel's value: its TUNER_PRODUCTS index
    std::vector<std::vector<char>> present_list;              // [product][token]: 1 if the kernel has the field (the kernel token: always)

    /// Gives a field's name: "kernel", TUNER_SETTING_NAMES' or "threads".
    ///
    ///   field_val   TUNER_KERNEL_FIELD, a TunerSettingField or TUNER_THREADS_FIELD
    static const char* name_of(int field_val) {
        return field_val == TUNER_KERNEL_FIELD ? "kernel" : field_val == TUNER_THREADS_FIELD ? "threads" : TUNER_SETTING_NAMES[field_val];
    }
    /// Gives a field's value in a product's setting.
    ///
    ///   field_val       TUNER_KERNEL_FIELD, a TunerSettingField or TUNER_THREADS_FIELD
    ///   product_index   the setting's kernel, in TUNER_PRODUCTS
    ///   setting         the setting
    static int value_of(int field_val, int product_index, const TunerSetting& setting) {
        return field_val == TUNER_KERNEL_FIELD ? product_index : field_val == TUNER_THREADS_FIELD ? tuner_threads(setting) : setting[field_val];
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
            run_val.peak_milliseconds = fp8_peak_milliseconds(run_val.rows, run_val.columns, run_val.sum_length, run_val.peak_bf16_tflops);
            run_val.label = std::log(run_val.peak_milliseconds / run_val.milliseconds);
            auto lowest_column_val = column_map.find("sm_megahertz_lowest"), highest_column_val = column_map.find("sm_megahertz_highest");
            if (lowest_column_val != column_map.end()) run_val.sm_lowest = atof(cells_list[lowest_column_val->second].c_str());
            if (highest_column_val != column_map.end()) run_val.sm_highest = atof(cells_list[highest_column_val->second].c_str());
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

/// Gives a field by its name: TUNER_KERNEL_FIELD, a TunerSettingField, TUNER_THREADS_FIELD, or -1.
///
///   name_val   "kernel", "row_groups", ..., "threads"
static int dictionary_field(const std::string& name_val) {
    for (int field_val = 0; field_val <= TUNER_KERNEL_FIELD; field_val++)
        if (name_val == TunerVocabulary::name_of(field_val)) return field_val;
    return -1;
}

/// Gives the shared dictionary's fields from space.cuh: the kernel first, then every field any kernel's settings vary
/// (TUNER_SETTING_NAMES' order, then threads); each one's values, smallest first; and the fields each kernel varies.
///
///   values_list_ptr          written: each field's values (the kernel's: every TUNER_PRODUCTS index)
///   kernel_fields_list_ptr   written: [product] the fields its settings vary (the kernel field not among them)
static std::vector<int> shared_fields(std::vector<std::vector<int>>* values_list_ptr, std::vector<std::set<int>>* kernel_fields_list_ptr) {
    // A field all of a kernel's settings give one value (pingpong outside mlp_up, the split store outside the
    // weight_grads) tells the model nothing about that kernel: masked for it. A field no kernel varies: no token.
    std::vector<std::set<int>> values_sets(TUNER_THREADS_FIELD + 1);
    kernel_fields_list_ptr->assign(TUNER_PRODUCT_COUNT, std::set<int>());
    for (int product_index_val = 0; product_index_val < TUNER_PRODUCT_COUNT; product_index_val++) {
        std::vector<std::set<int>> kernel_values_sets(TUNER_THREADS_FIELD + 1);
        for (const TunerSetting& setting_val : tuner_all_settings(product_index_val))
            for (int field_val = 0; field_val <= TUNER_THREADS_FIELD; field_val++)
                kernel_values_sets[field_val].insert(TunerVocabulary::value_of(field_val, product_index_val, setting_val));
        for (int field_val = 0; field_val <= TUNER_THREADS_FIELD; field_val++)
            if (kernel_values_sets[field_val].size() > 1) {
                (*kernel_fields_list_ptr)[product_index_val].insert(field_val);
                values_sets[field_val].insert(kernel_values_sets[field_val].begin(), kernel_values_sets[field_val].end());
            }
    }
    std::vector<int> fields_list = {TUNER_KERNEL_FIELD};
    values_list_ptr->assign(1, std::vector<int>(TUNER_PRODUCT_COUNT));
    std::iota(values_list_ptr->front().begin(), values_list_ptr->front().end(), 0);
    for (int field_val = 0; field_val <= TUNER_THREADS_FIELD; field_val++)
        if (!values_sets[field_val].empty()) {
            fields_list.push_back(field_val);
            values_list_ptr->push_back(std::vector<int>(values_sets[field_val].begin(), values_sets[field_val].end()));
        }
    return fields_list;
}

/// Reads the shared dictionary from its JSON file: its fields (the model's tokens, in order), their values and ids, and
/// the fields each kernel has.
///
///   path_val   the file
static TunerVocabulary read_dictionary(const std::string& path_val) {
    // {"categorical": [{"field": "kernel", "ids": {"qkv": 1, ...}}, {"field": "row_groups", "ids": {"1": 1, "2": 2}}, ...],
    //  "kernels": {"qkv": ["row_groups", ...], ...}, "numeric": [...]}: the kernel first, then any of the setting's fields
    // and threads, each once; the ids 1 and up; each of the 15 kernels with the fields it has; the numbers the model's
    std::ifstream dictionary_file(path_val);
    if (!dictionary_file) stop(("cannot read the dictionary " + path_val + " (train_tuner dictionary writes it)").c_str());
    std::string text_val((std::istreambuf_iterator<char>(dictionary_file)), std::istreambuf_iterator<char>());
    size_t position_val = 0;
    JsonValue root_val = read_json(text_val, position_val);
    const JsonValue& numeric_val = root_val.at("numeric");
    if (numeric_val.items.size() != TUNER_NUMERIC_FIELDS) stop((path_val + ": the model reads " + std::to_string(TUNER_NUMERIC_FIELDS) + " numbers").c_str());
    for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++)
        if (numeric_val.items[n].text != TUNER_NUMERIC_NAMES[n])
            stop((path_val + ": number " + std::to_string(n) + " must be " + TUNER_NUMERIC_NAMES[n]).c_str());
    // 1. the fields, their values and ids
    TunerVocabulary vocabulary;
    for (const JsonValue& entry_val : root_val.at("categorical").items) {
        int field_val = dictionary_field(entry_val.at("field").text);
        if (field_val < 0 || std::find(vocabulary.fields_list.begin(), vocabulary.fields_list.end(), field_val) != vocabulary.fields_list.end())
            stop((path_val + ": \"" + entry_val.at("field").text + "\" is not a field (or comes twice)").c_str());
        vocabulary.fields_list.push_back(field_val);
        vocabulary.ids_list.emplace_back();
        for (const std::pair<std::string, JsonValue>& id_val : entry_val.at("ids").members) {
            if (id_val.second.number < 1) stop((path_val + ": " + entry_val.at("field").text + "'s ids start at 1").c_str());
            int value_val = field_val == TUNER_KERNEL_FIELD ? tuner_product_index(id_val.first) : atoi(id_val.first.c_str());
            if (value_val < 0) stop((path_val + ": " + id_val.first + " is not a kernel of space.cuh").c_str());
            vocabulary.ids_list.back().push_back({value_val, (int)id_val.second.number});
        }
    }
    if (vocabulary.fields_list.empty() || vocabulary.fields_list.front() != TUNER_KERNEL_FIELD)
        stop((path_val + ": the first field is the kernel").c_str());
    // 2. each kernel's fields: the kernel token always, the rest as listed
    const JsonValue& kernels_val = root_val.at("kernels");
    vocabulary.present_list.assign(TUNER_PRODUCT_COUNT, std::vector<char>(vocabulary.fields_list.size(), 0));
    for (int product_index_val = 0; product_index_val < TUNER_PRODUCT_COUNT; product_index_val++) {
        vocabulary.present_list[product_index_val][0] = 1;
        for (const JsonValue& name_val : kernels_val.at(TUNER_PRODUCTS[product_index_val].name).items) {
            auto found_val = std::find(vocabulary.fields_list.begin(), vocabulary.fields_list.end(), dictionary_field(name_val.text));
            if (found_val == vocabulary.fields_list.end())
                stop((path_val + ": " + TUNER_PRODUCTS[product_index_val].name + "'s field " + name_val.text + " is not a dictionary field").c_str());
            vocabulary.present_list[product_index_val][found_val - vocabulary.fields_list.begin()] = 1;
        }
    }
    return vocabulary;
}

/// Stops unless the dictionary has space.cuh's fields, in order, and each kernel's (its values may differ: a new value
/// gets the unseen id 0).
///
///   vocabulary   read_dictionary's
static void check_dictionary(const TunerVocabulary& vocabulary) {
    std::vector<std::vector<int>> values_list;
    std::vector<std::set<int>> kernel_fields_list;
    std::vector<int> fields_list = shared_fields(&values_list, &kernel_fields_list);
    bool same_val = fields_list == vocabulary.fields_list;
    for (int product_index_val = 0; same_val && product_index_val < TUNER_PRODUCT_COUNT; product_index_val++)
        for (size_t position_val = 1; position_val < fields_list.size(); position_val++)
            same_val = same_val && (kernel_fields_list[product_index_val].count(fields_list[position_val]) > 0) ==
                                       (vocabulary.present_list[product_index_val][position_val] != 0);
    if (!same_val) stop("the dictionary's fields are not space.cuh's (a kernel's settings changed): ./bin/train_tuner dictionary writes it again");
}

/// Writes the shared dictionary as JSON from space.cuh: the kernel, then each field any kernel varies, its values
/// smallest first, ids 1 and up; each kernel's fields; the numbers.
///
///   path_val   the file
static void write_dictionary(const std::string& path_val) {
    std::vector<std::vector<int>> values_list;
    std::vector<std::set<int>> kernel_fields_list;
    std::vector<int> fields_list = shared_fields(&values_list, &kernel_fields_list);
    FILE* dictionary_file_ptr = fopen(path_val.c_str(), "w");
    if (dictionary_file_ptr == nullptr) stop(("cannot write " + path_val).c_str());
    fprintf(dictionary_file_ptr, "{\n  \"about\": \"the tuner's dictionary, shared by every kernel: its fields (the model's tokens, in order: the "
                                 "target kernel, then each field any kernel's settings vary), each one's values and the id the model gives each (0: a "
                                 "value it never saw); the fields each kernel has (the others masked for it); the numbers it reads. train_tuner "
                                 "search reads it; train_tuner dictionary writes it from cuda/tuner/space.cuh.\",\n  \"categorical\": [\n");
    for (size_t position_val = 0; position_val < fields_list.size(); position_val++) {
        fprintf(dictionary_file_ptr, "    {\"field\": \"%s\", \"ids\": {", TunerVocabulary::name_of(fields_list[position_val]));
        for (size_t i = 0; i < values_list[position_val].size(); i++) {
            int value_val = values_list[position_val][i];
            if (fields_list[position_val] == TUNER_KERNEL_FIELD) fprintf(dictionary_file_ptr, "%s\"%s\": %zu", i ? ", " : "", TUNER_PRODUCTS[value_val].name, i + 1);
            else fprintf(dictionary_file_ptr, "%s\"%d\": %zu", i ? ", " : "", value_val, i + 1);
        }
        fprintf(dictionary_file_ptr, "}}%s\n", position_val + 1 < fields_list.size() ? "," : "");
    }
    fprintf(dictionary_file_ptr, "  ],\n  \"kernels\": {\n");
    for (int product_index_val = 0; product_index_val < TUNER_PRODUCT_COUNT; product_index_val++) {
        fprintf(dictionary_file_ptr, "    \"%s\": [", TUNER_PRODUCTS[product_index_val].name);
        bool first_val = true;
        for (int field_val : fields_list)
            if (kernel_fields_list[product_index_val].count(field_val)) {
                fprintf(dictionary_file_ptr, "%s\"%s\"", first_val ? "" : ", ", TunerVocabulary::name_of(field_val));
                first_val = false;
            }
        fprintf(dictionary_file_ptr, "]%s\n", product_index_val + 1 < TUNER_PRODUCT_COUNT ? "," : "");
    }
    fprintf(dictionary_file_ptr, "  },\n  \"numeric\": [");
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
    double compute_milliseconds_val = run_val.peak_milliseconds;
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

/// Writes one line's model inputs: its categorical ids (the dictionary's fields, -1 where its kernel has none) and
/// scaled numbers.
///
///   categorical_ptr   the dictionary's fields: written
///   numeric_ptr       TUNER_NUMERIC_FIELDS: written
///   run_val           the line
///   vocabulary, scales   the model's
static void encode_line(int* categorical_ptr, float* numeric_ptr, const TimedRun& run_val, const TunerVocabulary& vocabulary,
                        const TunerScales& scales) {
    // A field the line's kernel does not have: -1, masked (its token 0, no token sees it)
    const std::vector<char>& present_list = vocabulary.present_list[run_val.product_index];
    for (size_t position_val = 0; position_val < vocabulary.fields_list.size(); position_val++)
        categorical_ptr[position_val] = present_list[position_val]
            ? vocabulary.index_of((int)position_val, TunerVocabulary::value_of(vocabulary.fields_list[position_val], run_val.product_index, run_val.setting))
            : -1;
    double numbers_list[TUNER_NUMERIC_FIELDS];
    raw_numbers(numbers_list, run_val);
    for (int n = 0; n < TUNER_NUMERIC_FIELDS; n++) numeric_ptr[n] = (float)((numbers_list[n] - scales.mean_list[n]) / scales.deviation_list[n]);
}

/// Gives the model's config from its dictionary: each field's embedding rows.
///
///   vocabulary   the shared dictionary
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
    int fields_count_val = (int)vocabulary.fields_list.size(), kernels_count_val = TUNER_PRODUCT_COUNT;   // the dictionary it was trained with
    fwrite(&kernels_count_val, sizeof(int), 1, model_file_ptr);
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
    for (const std::vector<char>& present_list : vocabulary.present_list)             // each kernel's fields: 1 has, 0 masked
        fwrite(present_list.data(), sizeof(char), present_list.size(), model_file_ptr);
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
        run_val.peak_milliseconds = fp8_peak_milliseconds(run_val.rows, run_val.columns, run_val.sum_length, run_val.peak_bf16_tflops);
        runs.push_back(run_val);
    }
    return runs;
}

/// One shape of the ladder: the model's tokens and width.
struct TunerShape {
    int tokens, width;
};

/// Gives the kernels to search, in TUNER_PRODUCTS' order: --kernels, or all of them.
///
///   options   --kernels (space.cuh's names, commas between)
static std::vector<int> kernels_of(const Options& options) {
    std::vector<char> chosen_list(TUNER_PRODUCT_COUNT, options.flag("kernels") ? 0 : 1);
    if (options.flag("kernels")) {
        std::stringstream text_stream(options.text("kernels"));
        std::string name_val;
        while (std::getline(text_stream, name_val, ',')) {
            if (name_val.empty()) continue;
            int product_index_val = tuner_product_index(name_val);
            if (product_index_val < 0) stop((name_val + " is not a kernel (space.cuh's TUNER_PRODUCTS)").c_str());
            chosen_list[product_index_val] = 1;
        }
    }
    std::vector<int> products_list;
    for (int product_index_val = 0; product_index_val < TUNER_PRODUCT_COUNT; product_index_val++)
        if (chosen_list[product_index_val]) products_list.push_back(product_index_val);
    if (products_list.empty()) stop("--kernels names no kernel");
    return products_list;
}

/// Gives the shapes to search, the smallest first: --shapes, or --tokens and --width, or TUNER_DEFAULT_SHAPES.
///
///   products_list   the kernels searched: their sizes order the shapes
///   options         --shapes (<tokens>x<width>, commas between), or --tokens and --width (one shape)
static std::vector<TunerShape> ladder_of(const std::vector<int>& products_list, const Options& options) {
    // The model carries from one shape to the next, so the small shapes (cheap to time) teach it before the big ones:
    // the ladder runs by the kernels' multiply-adds (rows x columns x sum, added over the kernels searched), the
    // smallest first, whatever order was given.
    std::string text_val = options.flag("shapes") ? options.text("shapes")
                           : options.flag("tokens") || options.flag("width") ? options.text("tokens") + "x" + options.text("width")
                                                                             : std::string(TUNER_DEFAULT_SHAPES);
    std::vector<TunerShape> shapes_list;
    std::stringstream text_stream(text_val);
    std::string shape_text_val;
    while (std::getline(text_stream, shape_text_val, ',')) {
        if (shape_text_val.empty()) continue;
        TunerShape shape_val = {0, 0};
        if (sscanf(shape_text_val.c_str(), "%dx%d", &shape_val.tokens, &shape_val.width) != 2 || shape_val.tokens <= 0 || shape_val.width <= 0)
            stop(("a shape is <tokens>x<width>, not " + shape_text_val).c_str());
        if (std::none_of(shapes_list.begin(), shapes_list.end(), [&](const TunerShape& listed_val) {
                return listed_val.tokens == shape_val.tokens && listed_val.width == shape_val.width;
            }))
            shapes_list.push_back(shape_val);
    }
    if (shapes_list.empty()) stop("--shapes names no shape");
    auto order_of = [&](const TunerShape& shape_val) {
        double work_val = 0.0;
        for (int product_index : products_list) {
            const TunerProduct& product_val = TUNER_PRODUCTS[product_index];
            work_val += (double)product_val.rows.at(shape_val.tokens, shape_val.width) * (double)product_val.columns.at(shape_val.tokens, shape_val.width) *
                        (double)product_val.sum_length.at(shape_val.tokens, shape_val.width);
        }
        return std::make_tuple(work_val, shape_val.tokens, shape_val.width);
    };
    std::sort(shapes_list.begin(), shapes_list.end(), [&](const TunerShape& a, const TunerShape& b) { return order_of(a) < order_of(b); });
    return shapes_list;
}

/// A kernel the search tunes: its folder, its collector, its occupancy and settings.
struct TunerTarget {
    int product_index;
    std::string name;                                 // TUNER_PRODUCTS'
    std::string folder;                               // TUNER_FOLDER<name>/: occupancy.csv and its timings, a CSV a shape
    std::string collector;                            // its collector: <collectors>/collect_<name>_8bit
    std::map<std::vector<int>, int> at_once_map;      // each compiled setting's blocks at once on this GPU
    std::vector<TunerSetting> settings_list;          // every setting (tuner_all_settings)
    TunerSetting file_setting;                        // the kernel file's today
};

/// search: the best setting of each kernel at each shape of a ladder, the smallest shape first, one model for them all.
///
///   options   --kernels (names, commas between; every kernel by default), --shapes (<tokens>x<width>, commas between; or
///             --tokens and --width, one shape), --collectors (./bin: collect_<product>_8bit there), --dictionary
///             (cuda/tuner/dictionary.json), --rounds (20 a kernel at a shape), --per-round (16), --explore (4 of them
///             random), --patience (3), --round-steps (300), --groups-per-step (4), --seed, --unlimited, --clock-mhz
///             (the held SM clock, check_clock's; 0: not checked), --clock-tolerance (15 MHz), --margin (0.01), the
///             optimizers'
static void search_command(const Options& options) {
    // The target is the GPU's FP8 peak (an H100's: twice its bfloat16 tensor-core peak): each setting is timed once,
    // alone, and its label is the log of its share of the peak (fp8_peak_milliseconds / its time), so every line of
    // every kernel and shape has the same fixed target and no default is timed around it. With --clock-mhz (the SM
    // clock held: locked, or the machine's own; check_clock tells which) the collector reads the SM clock while it
    // times, and a line off the held clock (by more than --clock-tolerance) is dropped. At each shape, the smallest
    // first, each kernel in turn: round 0 times the kernel file's setting and random ones until the model has been
    // trained, then the file's setting, the model's best and random ones (half of them random for a kernel not yet
    // timed: its token is new to the model); each round after trains the model on everything timed (every kernel, this
    // shape and the smaller), printing its loss, scores every setting of this kernel not yet timed here, and times the
    // best predicted and a few random, until --patience rounds find nothing faster, --rounds are done, or every setting
    // is timed (--rounds 0 or --patience 0: no limit; --unlimited: both). The fastest timed wins when its share of the
    // peak is --margin over the file's setting's, else the file's setting stays; printed as the kernel file's
    // #defines. cuda/tests/test_vs_cublas_8bit.cu then sets the kernel files' settings against cuBLAS.

    // 1. the kernels, the ladder, the options
    std::vector<int> products_list = kernels_of(options);
    std::vector<TunerShape> shapes_list = ladder_of(products_list, options);
    std::string collectors_val = options.text("collectors", "./bin");
    int rounds_val = (int)options.number("rounds", 20), per_round_val = (int)options.number("per-round", 16);
    int explore_val = (int)options.number("explore", 4), patience_val = (int)options.number("patience", 3);
    int round_steps_val = (int)options.number("round-steps", 300), seed_val = (int)options.number("seed", 0);
    int groups_per_step_val = std::max(1, (int)options.number("groups-per-step", 4));
    double held_val = options.number("clock-mhz", 0.0), clock_tolerance_val = options.number("clock-tolerance", 15.0);
    double margin_val = options.number("margin", 0.01);
    if (options.flag("unlimited")) rounds_val = 0, patience_val = 0;      // 0: no limit; a search stops when every setting is timed
    auto shape_text = [](const TunerShape& shape_val) { return std::to_string(shape_val.tokens) + "_" + std::to_string(shape_val.width); };
    auto run_collector = [&](const TunerTarget& target_val, const TunerShape& shape_val, const std::string& csv_val, const std::string& last_val) {
        std::string command_val = target_val.collector + " " + std::to_string(shape_val.tokens) + " " + std::to_string(shape_val.width) + " " +
                                  csv_val + " " + last_val;
        printf("    $ %s\n", command_val.c_str());
        fflush(stdout);
        if (system(command_val.c_str()) != 0) stop(("the collector failed: " + command_val).c_str());
    };
    // a shortlist of a kernel timed at a shape into csv_val, each setting once, alone
    auto time_settings = [&](const TunerTarget& target_val, const TunerShape& shape_val, const std::vector<TunerSetting>& settings_to_time,
                             const std::string& csv_val) {
        std::string next_path_val = target_val.folder + "search_" + shape_text(shape_val) + "_next.txt";    // the round's shortlist
        FILE* next_file_ptr = fopen(next_path_val.c_str(), "w");
        if (next_file_ptr == nullptr) stop(("cannot write " + next_path_val).c_str());
        for (const TunerSetting& setting_val : settings_to_time) {
            for (int field_val = 0; field_val < TUNER_SETTING_FIELDS; field_val++) fprintf(next_file_ptr, field_val ? " %d" : "%d", setting_val[field_val]);
            fprintf(next_file_ptr, "\n");
        }
        fclose(next_file_ptr);
        run_collector(target_val, shape_val, csv_val, next_path_val);
    };
    // a line timed off the held clock: a reading more than clock_tolerance from it (--clock-mhz given; no reading: kept)
    auto off_clock = [&](const TimedRun& run_val) {
        return held_val > 0.0 && run_val.sm_lowest > 0.0 &&
               (run_val.sm_lowest < held_val - clock_tolerance_val || run_val.sm_highest > held_val + clock_tolerance_val);
    };
    // a kernel's timed lines at a shape in a CSV, the lines off the held clock dropped and counted into off_clock_ptr
    auto timed_lines = [&](const std::string& csv_val, const TunerTarget& target_val, const TunerShape& shape_val, int* off_clock_ptr) {
        std::vector<TimedRun> lines_list;
        int off_clock_val = 0;
        for (const TimedRun& run_val : read_runs({csv_val})) {
            if (run_val.product_index != target_val.product_index || run_val.tokens != shape_val.tokens || run_val.width != shape_val.width) continue;
            if (off_clock(run_val)) off_clock_val++;
            else lines_list.push_back(run_val);
        }
        if (off_clock_ptr != nullptr) *off_clock_ptr = off_clock_val;
        return lines_list;
    };
    auto by_label = [](const TimedRun& a, const TimedRun& b) { return a.label > b.label; };
    auto peak_share = [](const TimedRun& run_val) { return 100.0 * run_val.peak_milliseconds / run_val.milliseconds; };   // % of the FP8 peak

    // 2. each kernel's folder, settings and occupancy (its compiled settings' blocks at once: any shape's)
    std::vector<TunerTarget> targets_list;
    for (int product_index : products_list) {
        TunerTarget target_val;
        target_val.product_index = product_index, target_val.name = TUNER_PRODUCTS[product_index].name;
        target_val.folder = std::string(TUNER_FOLDER) + target_val.name + "/";
        target_val.collector = collectors_val + "/collect_" + target_val.name + "_8bit";
        std::filesystem::create_directories(target_val.folder);
        target_val.settings_list = tuner_all_settings(product_index);
        target_val.file_setting = tuner_file_setting(product_index);
        run_collector(target_val, shapes_list.front(), target_val.folder + "occupancy.csv", "--occupancy");
        target_val.at_once_map = read_occupancy(target_val.folder + "occupancy.csv");
        targets_list.push_back(target_val);
    }
    size_t K = targets_list.size(), S = shapes_list.size();
    printf("%zu kernels:", K);
    for (const TunerTarget& target_val : targets_list) printf(" %s (%zu settings)", target_val.name.c_str(), target_val.settings_list.size());
    printf("\n%zu shapes, the smallest first:", S);
    for (const TunerShape& shape_val : shapes_list) printf(" %dx%d", shape_val.tokens, shape_val.width);
    printf("\n");

    // 3. the model, one for every kernel and shape
    TunerVocabulary vocabulary = read_dictionary(options.text("dictionary", TUNER_FOLDER "dictionary.json"));
    check_dictionary(vocabulary);
    if ((int)vocabulary.fields_list.size() != TUNER_DICTIONARY_FIELDS)
        stop("the dictionary's fields are not model.cuh's TUNER_DICTIONARY_FIELDS: change both together");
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
    std::mt19937 generator_val(seed_val);
    const size_t B = 256;                                        // a step's list: settings drawn from the timed ones
    TunerActivations activations(B, config);
    Tensor labels_tensor = Tensor::zeros({B}), losses_tensor = Tensor::zeros({B});    // a loss a group: B groups at most
    float temperature_val = (float)options.number("temperature", 0.05), regression_weight_val = (float)options.number("regression-weight", 0.1);
    std::vector<int> categorical_list(B * config.categorical_count());
    std::vector<float> numeric_list(B * TUNER_NUMERIC_FIELDS), labels_list(B);
    // [kernel][shape]: every setting as lines to score; the timed lines, the best first
    std::vector<std::vector<std::vector<TimedRun>>> candidates_list(K, std::vector<std::vector<TimedRun>>(S));
    std::vector<std::vector<std::vector<TimedRun>>> timed_list(K, std::vector<std::vector<TimedRun>>(S));
    std::vector<std::pair<size_t, size_t>> timed_groups_list;   // the (kernel, shape) groups timed so far: the steps draw from them
    std::vector<char> kernel_timed_list(K, 0);                  // a kernel timed at some shape: its token known to the model
    TunerScales scales = {};
    bool scales_made_val = false;
    int step_val = 0;

    // one round's training at kernel kernel_index_val, shape shape_index_val: round_steps steps of B lines; gives the
    // loss's mean over the first and the last tenth of the steps
    auto train_round = [&](size_t kernel_index_val, size_t shape_index_val) {
        // Each step's B lines are groups, one (kernel, shape) each (the ranking is within a group; the squared error
        // ties every group to the same target, the FP8 peak): the first this kernel at this shape, the rest drawn from
        // every group timed so far; as many as groups-per-step and the groups allow, a power of 2 (B splits evenly).
        // Half of each group from its best tenth. A warmup then a cosine a round.
        int groups_val = 1;
        while (groups_val * 2 <= groups_per_step_val && groups_val * 2 <= (int)timed_groups_list.size() && (size_t)groups_val * 2 <= B) groups_val *= 2;
        size_t group_rows_val = B / groups_val;
        int warmup_val = std::max(1, (int)(TUNER_WARMUP_SHARE * round_steps_val));
        int tenth_val = std::max(1, round_steps_val / 10);
        double first_loss_val = 0.0, last_loss_val = 0.0;
        std::vector<float> group_losses_list(groups_val);
        for (int round_step_val = 1; round_step_val <= round_steps_val; round_step_val++) {
            for (int group_index_val = 0; group_index_val < groups_val; group_index_val++) {
                const std::pair<size_t, size_t>& group_val =
                    group_index_val == 0 ? std::make_pair(kernel_index_val, shape_index_val) : timed_groups_list[generator_val() % timed_groups_list.size()];
                const std::vector<TimedRun>& group_lines_list = timed_list[group_val.first][group_val.second];
                int top_count_val = std::max(1, (int)(group_lines_list.size() * TUNER_TOP_SHARE));
                for (size_t group_row_val = 0; group_row_val < group_rows_val; group_row_val++) {
                    const TimedRun& run_val = group_row_val < group_rows_val / 2 ? group_lines_list[generator_val() % top_count_val]
                                                                                 : group_lines_list[generator_val() % group_lines_list.size()];
                    size_t row_val = group_index_val * group_rows_val + group_row_val;
                    encode_line(&categorical_list[row_val * config.categorical_count()], &numeric_list[row_val * TUNER_NUMERIC_FIELDS], run_val, vocabulary, scales);
                    labels_list[row_val] = (float)run_val.label;
                }
            }
            activations.categorical.copy_from_cpu(categorical_list.data());
            activations.numeric.copy_from_cpu(numeric_list.data());
            labels_tensor.copy_from_cpu(labels_list.data());
            optimizer.zero_grads();
            tuner_forward(activations, optimizer.params(), config);
            tuner_ranking_loss_kernel<<<groups_val, TUNER_LOSS_THREADS_PER_BLOCK>>>(losses_tensor.data(), activations.scores_grad.data(), activations.scores.data(),
                                                                                  labels_tensor.data(), (int)group_rows_val, groups_val, temperature_val,
                                                                                  regression_weight_val);
            cudaCheck(cudaGetLastError());
            if (round_step_val <= tenth_val || round_step_val > round_steps_val - tenth_val) {     // the loss: the groups' mean
                cudaCheck(cudaMemcpy(group_losses_list.data(), losses_tensor.data(), groups_val * sizeof(float), cudaMemcpyDeviceToHost));
                double loss_val = std::accumulate(group_losses_list.begin(), group_losses_list.end(), 0.0) / groups_val;
                (round_step_val <= tenth_val ? first_loss_val : last_loss_val) += loss_val / tenth_val;
            }
            tuner_backward(optimizer.grads(), activations, optimizer.params(), config);
            float schedule_val = round_step_val <= warmup_val ? (float)round_step_val / warmup_val
                                 : 0.5f * (1.0f + cosf((float)M_PI * (round_step_val - warmup_val) / std::max(1, round_steps_val - warmup_val)));
            optimizer.step(++step_val, schedule_val);
        }
        return std::make_pair(first_loss_val, last_loss_val);
    };
    // a kernel's next settings at a shape appended to next_list: the best predicted not yet timed or listed (at most
    // TUNER_PER_COMPILED a compiled setting) to per_round - explore_count, then random ones to per_round; gives the
    // first one's predicted % of the FP8 peak (the score is the log of its share; 0: the model picked none)
    auto pick_next = [&](size_t kernel_index_val, size_t shape_index_val, std::vector<TunerSetting>& next_list, int explore_count_val) {
        const TunerTarget& target_val = targets_list[kernel_index_val];
        std::set<TunerSetting> taken_set(next_list.begin(), next_list.end());
        for (const TimedRun& run_val : timed_list[kernel_index_val][shape_index_val]) taken_set.insert(run_val.setting);
        const std::vector<TimedRun>& candidates_ref = candidates_list[kernel_index_val][shape_index_val];
        std::vector<int> lines_list(candidates_ref.size());
        std::iota(lines_list.begin(), lines_list.end(), 0);
        std::vector<float> scores_list = scores_of(candidates_ref, lines_list, optimizer.params(), config, vocabulary, scales, activations);
        std::stable_sort(lines_list.begin(), lines_list.end(), [&](int a, int b) { return scores_list[a] > scores_list[b]; });
        std::map<std::vector<int>, int> per_compiled_map;
        double predicted_share_val = 0.0;
        for (const TunerSetting& setting_val : next_list) per_compiled_map[std::vector<int>(setting_val.begin(), setting_val.begin() + TUNER_COMPILED_FIELDS)]++;
        for (int line_val : lines_list) {
            if ((int)next_list.size() >= per_round_val - explore_count_val) break;
            const TunerSetting& setting_val = candidates_ref[line_val].setting;
            std::vector<int> compiled_val(setting_val.begin(), setting_val.begin() + TUNER_COMPILED_FIELDS);
            if (taken_set.count(setting_val) || per_compiled_map[compiled_val] >= TUNER_PER_COMPILED) continue;
            per_compiled_map[compiled_val]++;
            taken_set.insert(setting_val);
            if (predicted_share_val == 0.0) predicted_share_val = 100.0 * std::exp((double)scores_list[line_val]);
            next_list.push_back(setting_val);
        }
        std::vector<int> order_list(target_val.settings_list.size());
        std::iota(order_list.begin(), order_list.end(), 0);
        std::shuffle(order_list.begin(), order_list.end(), generator_val);
        for (int index_val : order_list) {
            if ((int)next_list.size() >= per_round_val) break;
            const TunerSetting& setting_val = target_val.settings_list[index_val];
            if (taken_set.insert(setting_val).second) next_list.push_back(setting_val);
        }
        return predicted_share_val;
    };

    // 4. the shapes, the smallest first; each kernel at each
    std::vector<std::vector<std::string>> summary_list(K);      // [kernel]: a line a shape
    for (size_t shape_index_val = 0; shape_index_val < S; shape_index_val++) {
        for (size_t kernel_index_val = 0; kernel_index_val < K; kernel_index_val++) {
            const TunerShape& shape_val = shapes_list[shape_index_val];
            const TunerTarget& target_val = targets_list[kernel_index_val];
            std::vector<TimedRun>& group_timed_list = timed_list[kernel_index_val][shape_index_val];
            std::string data_path_val = target_val.folder + "search_" + shape_text(shape_val) + ".csv";          // every setting timed, a line each
            std::remove(data_path_val.c_str());                   // a search starts from nothing timed at it
            printf("\n── shape %zu of %zu, kernel %zu of %zu: %s at %d tokens, width %d ──\n", shape_index_val + 1, S, kernel_index_val + 1, K,
                   target_val.name.c_str(), shape_val.tokens, shape_val.width);

            // round 0: the kernel file's setting with random ones until the model is trained, then with the model's best
            // (and half random for a kernel the model has not met)
            std::vector<TunerSetting> first_list = {target_val.file_setting};
            if (timed_groups_list.empty()) {
                std::vector<int> order_list(target_val.settings_list.size());
                std::iota(order_list.begin(), order_list.end(), 0);
                std::shuffle(order_list.begin(), order_list.end(), generator_val);
                for (int index_val : order_list) {
                    if ((int)first_list.size() >= per_round_val) break;
                    if (std::find(first_list.begin(), first_list.end(), target_val.settings_list[index_val]) == first_list.end())
                        first_list.push_back(target_val.settings_list[index_val]);
                }
                printf("round 0 times the file's setting and %zu random\n", first_list.size() - 1);
                time_settings(target_val, shape_val, first_list, data_path_val);
            } else {
                int explore_count_val = kernel_timed_list[kernel_index_val] ? explore_val : per_round_val / 2;
                pick_next(kernel_index_val, shape_index_val, first_list, explore_count_val);
                printf("round 0 times the file's setting, the model's best and %d random: %zu (the model trained on %zu groups)\n", explore_count_val,
                       first_list.size() - 1, timed_groups_list.size());
                time_settings(target_val, shape_val, first_list, data_path_val);
            }
            // the first timing: the target (the GPU's FP8 peak), every kernel's settings at every shape as lines to score
            // (the GPU's numbers from round 0's first line), and the model's input scales from all of them, so one model
            // reads every kernel and shape alike
            if (!scales_made_val) {
                std::vector<TimedRun> first_lines_list = read_runs({data_path_val});
                if (first_lines_list.empty()) stop("the collector timed nothing");
                const TimedRun& gpu_run_val = first_lines_list.front();
                printf("the target: %s's FP8 peak, %.0f TFLOP/s (twice its bfloat16 tensor-core peak)%s\n", gpu_run_val.gpu.c_str(),
                       2.0 * gpu_run_val.peak_bf16_tflops, gpu_run_val.gpu.find("H100") == std::string::npos ? "; not an H100: the kernels will run on one" : "");
                if (held_val > 0.0) printf("the SM clock held at %.0f MHz (within %.0f): a line timed off it is dropped\n", held_val, clock_tolerance_val);
                std::vector<TimedRun> every_candidate_list;
                for (size_t k = 0; k < K; k++)
                    for (size_t s = 0; s < S; s++) {
                        candidates_list[k][s] = candidate_runs(targets_list[k].product_index, shapes_list[s].tokens, shapes_list[s].width,
                                                               gpu_run_val, targets_list[k].at_once_map, targets_list[k].settings_list);
                        every_candidate_list.insert(every_candidate_list.end(), candidates_list[k][s].begin(), candidates_list[k][s].end());
                    }
                scales = make_scales(every_candidate_list);
                scales_made_val = true;
            }

            // the rounds
            int stale_val = 0, off_clock_val = 0, counted_off_clock_val = 0, shortlist_size_val = (int)first_list.size();
            double best_label_val = -1e30;                        // a round is new when its best beats the best before by 0.1%
            bool group_listed_val = false;
            for (int round_val = 1; rounds_val <= 0 || round_val <= rounds_val; round_val++) {
                // what is timed so far (off the held clock dropped; a whole shortlist off it stops the search); the
                // best; stop when it has not moved for patience rounds
                group_timed_list = timed_lines(data_path_val, target_val, shape_val, &off_clock_val);
                if (off_clock_val > counted_off_clock_val) {
                    printf("  %d of the last %d timed off the held clock: dropped (the model may pick them again)\n",
                           off_clock_val - counted_off_clock_val, shortlist_size_val);
                    if (off_clock_val - counted_off_clock_val >= shortlist_size_val)
                        stop("the whole shortlist was timed off the held clock: the clock is not held (./bin/check_clock, or no --clock-mhz)");
                    counted_off_clock_val = off_clock_val;
                }
                if (group_timed_list.empty()) stop("the collector timed nothing");
                if (!group_listed_val) timed_groups_list.push_back({kernel_index_val, shape_index_val}), group_listed_val = true;
                std::sort(group_timed_list.begin(), group_timed_list.end(), by_label);
                const TimedRun& best_run_val = group_timed_list.front();     // the largest share of the peak
                bool new_val = best_run_val.label > best_label_val + std::log(1.001);
                if (new_val) best_label_val = best_run_val.label, stale_val = 0;
                else stale_val++;
                printf("round %d: %zu timed, the best %.1f%% of the FP8 peak (%.4f ms)%s\n", round_val, group_timed_list.size(),
                       peak_share(best_run_val), best_run_val.milliseconds, new_val ? ", new" : "");
                fflush(stdout);
                if (patience_val > 0 && stale_val >= patience_val) break;
                std::pair<double, double> loss_pair = train_round(kernel_index_val, shape_index_val);
                std::vector<TunerSetting> next_list;
                double predicted_share_val = pick_next(kernel_index_val, shape_index_val, next_list, explore_val);
                printf("  training: the loss %.4f over the round's first tenth, %.4f over its last; the best timed %.1f%% of the FP8 peak, "
                       "the model's next pick predicted %.1f%%\n", loss_pair.first, loss_pair.second, peak_share(best_run_val), predicted_share_val);
                fflush(stdout);
                if (next_list.empty()) break;                     // every setting timed
                time_settings(target_val, shape_val, next_list, data_path_val);
                shortlist_size_val = (int)next_list.size();
            }
            // the last round's lines too: the next groups train on them
            group_timed_list = timed_lines(data_path_val, target_val, shape_val, nullptr);
            std::sort(group_timed_list.begin(), group_timed_list.end(), by_label);
            kernel_timed_list[kernel_index_val] = 1;

            // the model so far (kept if a later search stops)
            save_model(std::string(TUNER_FOLDER) + "model.bin", vocabulary, scales, optimizer);
            printf("\nsaved %smodel.bin; every timed setting in %s\n", TUNER_FOLDER, data_path_val.c_str());

            // the winner: the fastest timed, if its share of the peak is margin over the file's setting's; else the file's
            const TimedRun& best_val = group_timed_list.front();
            auto file_found_val = std::find_if(group_timed_list.begin(), group_timed_list.end(),
                                               [&](const TimedRun& run_val) { return run_val.setting == target_val.file_setting; });
            char summary_text[256];
            if (file_found_val == group_timed_list.end()) printf("the file's setting: timed off the held clock, so not compared; ");
            else printf("the file's setting %.1f%% of the FP8 peak (%.4f ms); ", peak_share(*file_found_val), file_found_val->milliseconds);
            bool wins_val = file_found_val == group_timed_list.end() ||
                            (best_val.setting != target_val.file_setting && best_val.label > file_found_val->label + std::log(1.0 + margin_val));
            if (wins_val) {
                printf("the winner %.1f%% (%.4f ms); %s: %zu of %zu settings timed; ", peak_share(best_val), best_val.milliseconds, target_val.name.c_str(),
                       group_timed_list.size(), target_val.settings_list.size());
                print_defines(target_val.product_index, best_val);
                snprintf(summary_text, sizeof(summary_text), "  %6d x %5d  %5zu timed  the winner %.1f%% of the FP8 peak (%.4f ms)", shape_val.tokens,
                         shape_val.width, group_timed_list.size(), peak_share(best_val), best_val.milliseconds);
            } else {
                printf("none is %.0f%% faster: the file's setting stays; %s: %zu of %zu settings timed; ", 100.0 * margin_val, target_val.name.c_str(),
                       group_timed_list.size(), target_val.settings_list.size());
                print_defines(target_val.product_index, *file_found_val);
                snprintf(summary_text, sizeof(summary_text), "  %6d x %5d  %5zu timed  the file's setting stays, %.1f%% of the FP8 peak (%.4f ms)",
                         shape_val.tokens, shape_val.width, group_timed_list.size(), peak_share(*file_found_val), file_found_val->milliseconds);
            }
            summary_list[kernel_index_val].push_back(summary_text);
            fflush(stdout);
        }
    }

    // 5. the summary: each kernel's winner at each shape, the smallest first
    printf("\nthe ladder, the smallest shape first (one model: %smodel.bin; the test against cuBLAS: cuda/tests/test_vs_cublas_8bit.cu):\n",
           TUNER_FOLDER);
    for (size_t kernel_index_val = 0; kernel_index_val < K; kernel_index_val++) {
        printf("%s\n", targets_list[kernel_index_val].name.c_str());
        for (const std::string& summary_val : summary_list[kernel_index_val]) printf("%s\n", summary_val.c_str());
    }
}

/// Runs the tuner: search or dictionary; gives the exit code.
///
///   argc, argv   the command line: the command, then --name value ...
static int tuner_main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s search|dictionary --name value ... (see the top of train_tuner.cu)\n", argv[0]);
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
    if (command_val == "search") search_command(options);
    else if (command_val == "dictionary") {
        std::string path_val = options.text("dictionary", TUNER_FOLDER "dictionary.json");
        write_dictionary(path_val);
        printf("wrote %s\n", path_val.c_str());
    } else stop("the command is search or dictionary");
    return 0;
}

int main(int argc, char** argv) { return tuner_main(argc, argv); }
