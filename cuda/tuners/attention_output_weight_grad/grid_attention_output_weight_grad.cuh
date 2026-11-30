// grid_attention_output_weight_grad.cuh — attention_output_weight_grad_8bit's compiled settings, one list for both sides: space_attention_output_weight_grad.cuh gives them to the trainer at
// run time, collect_attention_output_weight_grad_8bit.cu compiles the kernel at each one (its template parameters) at compile time, from the
// kernel file's #defines. Nothing included.
//
// | name                 | what                                                                                          |
// |----------------------|-----------------------------------------------------------------------------------------------|
// | TunerCompiledGrid    | how many, then each compiled setting's 10 fields: row_groups, tile_columns, stages, cluster,   |
// |                      | producer_registers, in_flight, pingpong, promotion_steps, staged_rows, staged_row_padding      |
// | tuner_compiled_grid  | the grid, from the kernel file's producer registers, promotion and staged store               |

#ifndef GRID_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH
#define GRID_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH

#define TUNER_MAX_COMPILED 512                          // room in a grid: the largest kernel's has 250
#define TUNER_GRID_FIELDS 10                            // a compiled setting's fields (space_attention_output_weight_grad.cuh's TUNER_COMPILED_FIELDS)
#define TUNER_MAX_SQUARES 32                            // room for the squares: mlp_up's has 30

static constexpr int TUNER_SIDE_SQUARES[3][3] = {{2, 128, 4}, {2, 128, 3}, {1, 128, 4}};   // where the promotion and the staged store vary
static constexpr int TUNER_PROMOTIONS[] = {0, 1, 2, 4, 8};
static constexpr int TUNER_STAGED_ROWS[] = {16, 32, 64};
static constexpr int TUNER_STAGED_PADDINGS[] = {0, 4, 8, 16};

/// The compiled settings: how many, then each one's fields.
struct TunerCompiledGrid {
    int count;
    int settings[TUNER_MAX_COMPILED][TUNER_GRID_FIELDS];
};

/// Adds a compiled setting to a grid (past its room: counted, not written; the collector's static_assert stops that).
///
///   grid_val      the grid
///   fields_list   the setting's 10 fields
constexpr void tuner_grid_add(TunerCompiledGrid& grid_val, const int (&fields_list)[TUNER_GRID_FIELDS]) {
    if (grid_val.count < TUNER_MAX_COMPILED)
        for (int field_val = 0; field_val < TUNER_GRID_FIELDS; field_val++) grid_val.settings[grid_val.count][field_val] = fields_list[field_val];
    grid_val.count++;
}

/// Adds a square (row_groups, tile_columns, stages, pingpong) to a list of them.
///
///   squares_list   the list
///   count_val      how many it has
///   square_list    the square's 4 numbers
constexpr void tuner_square_add(int (&squares_list)[TUNER_MAX_SQUARES][4], int& count_val, const int (&square_list)[4]) {
    for (int field_val = 0; field_val < 4; field_val++) squares_list[count_val][field_val] = square_list[field_val];
    count_val++;
}

/// Gives every compiled setting of the kernel. The squares the tune swept (1 or 2 warpgroups x 64 or 128 columns x 1 to 4
/// sets; mlp_up with promotion 0: 256 columns, 1 x 1 to 4 and 2 x 1 to 3, and ping-pong 2 x 128 or 256 x 2 to 4), each in
/// clusters of 1 and 2 (ping-pong: 1), the producer's registers 24, 48 and the file's with 2 warpgroups (with 1: the
/// file's), every steps in flight up to stages - 1 (at most 3). Then the side settings: at TUNER_SIDE_SQUARES in clusters
/// of 1 and 2 (the file's registers, nothing in flight), every other promotion, and (the weight_grads) every other staged
/// store.
///
///   mlp_up_val           mlp_up: its 256-column and ping-pong squares
///   weight_grad_val      a weight_grad: the staged store varies
///   file_registers_val   the kernel file's PRODUCER_REGISTERS
///   file_promotion_val   its PROMOTION_STEPS
///   staged_rows_val      its STAGED_ROWS (a weight_grad's; else 0)
///   staged_padding_val   its STAGED_ROW_PADDING (a weight_grad's; else 0)
constexpr TunerCompiledGrid tuner_compiled_grid(bool mlp_up_val, bool weight_grad_val, int file_registers_val, int file_promotion_val,
                                                int staged_rows_val, int staged_padding_val) {
    // 1. the squares: row_groups, tile_columns, stages, pingpong
    int squares_list[TUNER_MAX_SQUARES][4] = {};
    int square_count_val = 0;
    for (int row_groups_val = 1; row_groups_val <= 2; row_groups_val++)
        for (int tile_columns_val = 64; tile_columns_val <= 128; tile_columns_val *= 2)
            for (int stages_val = 1; stages_val <= 4; stages_val++)
                tuner_square_add(squares_list, square_count_val, {row_groups_val, tile_columns_val, stages_val, 0});
    if (mlp_up_val && file_promotion_val == 0) {
        for (int stages_val = 1; stages_val <= 4; stages_val++) tuner_square_add(squares_list, square_count_val, {1, 256, stages_val, 0});
        for (int stages_val = 1; stages_val <= 3; stages_val++) tuner_square_add(squares_list, square_count_val, {2, 256, stages_val, 0});
        for (int tile_columns_val = 128; tile_columns_val <= 256; tile_columns_val *= 2)
            for (int stages_val = 2; stages_val <= 4; stages_val++)
                tuner_square_add(squares_list, square_count_val, {2, tile_columns_val, stages_val, 1});
    } else if (mlp_up_val) {
        for (int stages_val = 2; stages_val <= 4; stages_val++) tuner_square_add(squares_list, square_count_val, {2, 128, stages_val, 1});
    }
    // 2. each square in its clusters, registers and steps in flight
    TunerCompiledGrid grid_val = {};
    for (int square_index_val = 0; square_index_val < square_count_val; square_index_val++) {
        const int (&square_val)[4] = squares_list[square_index_val];
        // the registers: 24, 48 and the file's with 2 warpgroups, each once, smallest first; with 1 the file's
        int registers_list[3] = {file_registers_val, 0, 0};
        int register_count_val = 1;
        if (square_val[0] == 2) {
            int candidates_list[3] = {24, 48, file_registers_val};
            for (int i = 0; i < 3; i++)
                for (int j = i + 1; j < 3; j++)
                    if (candidates_list[j] < candidates_list[i]) {
                        int swap_val = candidates_list[i];
                        candidates_list[i] = candidates_list[j];
                        candidates_list[j] = swap_val;
                    }
            register_count_val = 0;
            for (int i = 0; i < 3; i++)
                if (register_count_val == 0 || registers_list[register_count_val - 1] != candidates_list[i])
                    registers_list[register_count_val++] = candidates_list[i];
        }
        int last_flight_val = square_val[2] - 1 < 3 ? square_val[2] - 1 : 3;
        for (int cluster_val = 1; cluster_val <= (square_val[3] ? 1 : 2); cluster_val++)
            for (int register_index_val = 0; register_index_val < register_count_val; register_index_val++)
                for (int in_flight_val = 0; in_flight_val <= last_flight_val; in_flight_val++)
                    tuner_grid_add(grid_val, {square_val[0], square_val[1], square_val[2], cluster_val, registers_list[register_index_val],
                                              in_flight_val, square_val[3], file_promotion_val, staged_rows_val, staged_padding_val});
    }
    // 3. the side settings
    for (const int (&side_val)[3] : TUNER_SIDE_SQUARES)
        for (int cluster_val = 1; cluster_val <= 2; cluster_val++) {
            for (int promotion_val : TUNER_PROMOTIONS)
                if (promotion_val != file_promotion_val)
                    tuner_grid_add(grid_val, {side_val[0], side_val[1], side_val[2], cluster_val, file_registers_val, 0, 0, promotion_val,
                                              staged_rows_val, staged_padding_val});
            if (weight_grad_val)
                for (int rows_val : TUNER_STAGED_ROWS)
                    for (int padding_val : TUNER_STAGED_PADDINGS)
                        if (rows_val != staged_rows_val || padding_val != staged_padding_val)
                            tuner_grid_add(grid_val, {side_val[0], side_val[1], side_val[2], cluster_val, file_registers_val, 0, 0,
                                                      file_promotion_val, rows_val, padding_val});
        }
    return grid_val;
}

#endif  // GRID_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH
