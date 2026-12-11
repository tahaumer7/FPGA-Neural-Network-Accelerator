// rv_bpred.v - configurable fetch-stage branch predictor.
//
//   BP = 0  static not-taken           (no fetch-stage state)
//   BP = 1  backward-taken/forward-not-taken (decided in ID by the core;
//           no fetch-stage state)
//   BP = 2  bimodal: BTB + 2-bit counters indexed by PC
//   BP = 3  gshare : BTB + 2-bit counters indexed by PC xor global history
//   BP = 4  gshare + return-address stack (RAS) for function returns
//
// Prediction is made combinationally from the fetch PC. All tables are
// trained non-speculatively from the EX stage, where branches resolve;
// in this pipeline an instruction that reaches EX is never squashed, so EX
// is the architectural commit point for control flow. The RAS is updated
// speculatively at fetch (or in ID for a call the BTB missed) and is
// repaired from a committed copy on a flush.
`include "rv32i_defs.vh"

module rv_bpred #(
    parameter BP        = 2,
    parameter BTB_BITS  = 6,
    parameter PHT_BITS  = 8,
    parameter GHR_BITS  = 8,
    parameter RAS_DEPTH = 4
) (
    input  wire        clk,
    input  wire        rst,
    // fetch-stage lookup
    input  wire [31:0] if_pc,
    input  wire        if_fire,       // the looked-up instruction moves on to ID
    input  wire        id_call,       // ID redirected a call the BTB missed: push RAS
    input  wire [31:0] id_pc,
    output wire        pred_taken,
    output wire [31:0] pred_target,
    output wire [PHT_BITS-1:0] pred_idx,
    // resolution from EX
    input  wire        ex_valid,
    input  wire [31:0] ex_pc,
    input  wire [2:0]  ex_cf,
    input  wire        ex_taken,
    input  wire [31:0] ex_target,
    input  wire [PHT_BITS-1:0] ex_idx,
    input  wire        ex_flush       // EX redirected the front-end
);
    localparam DYN   = (BP >= 2);
    localparam GSH   = (BP >= 3);
    localparam USE_RAS = (BP >= 4);
    localparam NBTB  = 1 << BTB_BITS;
    localparam NPHT  = 1 << PHT_BITS;
    localparam TAGW  = 30 - BTB_BITS;
    localparam RASW  = (RAS_DEPTH <= 2) ? 1 : $clog2(RAS_DEPTH);

    // BTB entry types
    localparam T_COND = 2'd0, T_JUMP = 2'd1, T_CALL = 2'd2, T_RET = 2'd3;

    generate if (!DYN) begin : g_static
        assign pred_taken  = 1'b0;
        assign pred_target = 32'd0;
        assign pred_idx    = {PHT_BITS{1'b0}};
    end else begin : g_dyn
        // ---------------- storage ----------------
        // BTB valid bits are reset. The counter table is a plain RAM
        // (LUT-RAM on an FPGA) with a power-on initial value and no reset:
        // predictor state is only a hint, so it never affects correctness.
        reg [NBTB-1:0]     btb_v;
        reg [TAGW-1:0]     btb_tag [0:NBTB-1];
        reg [31:0]         btb_tgt [0:NBTB-1];
        reg [1:0]          btb_typ [0:NBTB-1];
        reg [1:0]          pht     [0:NPHT-1];
        integer            k;
        initial for (k = 0; k < NPHT; k = k + 1) pht[k] = 2'b01;   // weakly not-taken
        reg [GHR_BITS-1:0] ghr;

        // ---------------- lookup ----------------
        wire [BTB_BITS-1:0] bi  = if_pc[BTB_BITS+1:2];
        wire [TAGW-1:0]     tag = if_pc[31:BTB_BITS+2];
        wire                hit = btb_v[bi] && (btb_tag[bi] == tag);
        wire [1:0]          typ = btb_typ[bi];

        wire [PHT_BITS-1:0] pc_idx = if_pc[PHT_BITS+1:2];
        wire [PHT_BITS-1:0] idx;
        if (GSH) begin : g_gs
            wire [PHT_BITS-1:0] h = ghr;   // zero-extended / truncated to the table width
            assign idx = pc_idx ^ h;
        end else begin : g_bi
            assign idx = pc_idx;
        end
        wire [1:0] ctr = pht[idx];

        // ---------------- return-address stack ----------------
        // Shift-register stacks, entry 0 (bits [31:0]) is the top.
        // ras_spec is updated at fetch, ras_arch when the call/return
        // resolves in EX; a flush copies arch -> spec.
        localparam RW = 32 * RAS_DEPTH;
        reg  [RW-1:0] ras_spec, ras_arch;
        reg  [RASW:0] sp_spec, sp_arch;     // valid entries (saturating)
        wire          ras_ok  = USE_RAS && (sp_spec != 0);
        wire [31:0]   ras_top = ras_spec[31:0];

        assign pred_taken  = hit && (typ != T_COND || ctr[1]);
        assign pred_target = (hit && typ == T_RET && ras_ok) ? ras_top : btb_tgt[bi];
        assign pred_idx    = idx;

        // ---------------- training ----------------
        wire [BTB_BITS-1:0] ebi     = ex_pc[BTB_BITS+1:2];
        wire                is_cond = (ex_cf == `CF_BRANCH);
        wire                is_cf   = (ex_cf != `CF_NONE);
        wire [1:0]          etyp = is_cond                       ? T_COND :
                                   (ex_cf == `CF_CALL)           ? T_CALL :
                                   (ex_cf == `CF_RET && USE_RAS) ? T_RET  : T_JUMP;
        wire [1:0]          ectr = pht[ex_idx];
        wire [1:0]          ectr_n = (ex_taken  && ectr != 2'b11) ? ectr + 2'b01 :
                                     (!ex_taken && ectr != 2'b00) ? ectr - 2'b01 : ectr;

        wire ex_call = USE_RAS && ex_valid && (ex_cf == `CF_CALL);
        wire ex_ret  = USE_RAS && ex_valid && (ex_cf == `CF_RET);
        wire [RW-1:0] arch_push = (RAS_DEPTH > 1) ? {ras_arch[RW-33:0], ex_pc + 32'd4} : ex_pc + 32'd4;
        wire [RW-1:0] arch_pop  = ras_arch >> 32;
        wire [RW-1:0] arch_n    = ex_call ? arch_push : ex_ret ? arch_pop : ras_arch;
        wire [RASW:0] sp_arch_n = (ex_call && sp_arch != RAS_DEPTH) ? sp_arch + 1'b1 :
                                  (ex_ret  && sp_arch != 0)         ? sp_arch - 1'b1 : sp_arch;
        wire [RW-1:0] spec_push = (RAS_DEPTH > 1) ? {ras_spec[RW-33:0], if_pc + 32'd4} : if_pc + 32'd4;
        wire [RW-1:0] spec_pop  = ras_spec >> 32;
        wire [RW-1:0] id_push   = (RAS_DEPTH > 1) ? {ras_spec[RW-33:0], id_pc + 32'd4} : id_pc + 32'd4;

        always @(posedge clk) begin
            if (rst) begin
                btb_v <= {NBTB{1'b0}};
                ghr   <= {GHR_BITS{1'b0}};
            end else begin
                if (ex_valid && is_cond && GSH) ghr <= {ghr[GHR_BITS-2:0], ex_taken};
                if (ex_valid && is_cf && ex_taken) btb_v[ebi] <= 1'b1;
            end
        end

        always @(posedge clk)
            if (!rst && ex_valid && is_cond) pht[ex_idx] <= ectr_n;

        always @(posedge clk) begin
            if (ex_valid && is_cf && ex_taken) begin
                btb_tag[ebi] <= ex_pc[31:BTB_BITS+2];
                btb_tgt[ebi] <= ex_target;
                btb_typ[ebi] <= etyp;
            end
        end

        always @(posedge clk) begin
            if (rst || !USE_RAS) begin
                ras_spec <= {RW{1'b0}}; ras_arch <= {RW{1'b0}};
                sp_spec  <= 0;          sp_arch  <= 0;
            end else begin
                ras_arch <= arch_n;
                sp_arch  <= sp_arch_n;
                if (ex_flush) begin
                    ras_spec <= arch_n;
                    sp_spec  <= sp_arch_n;
                end else if (id_call) begin
                    ras_spec <= id_push;
                    if (sp_spec != RAS_DEPTH) sp_spec <= sp_spec + 1'b1;
                end else if (if_fire && hit && typ == T_CALL) begin
                    ras_spec <= spec_push;
                    if (sp_spec != RAS_DEPTH) sp_spec <= sp_spec + 1'b1;
                end else if (if_fire && hit && typ == T_RET) begin
                    ras_spec <= spec_pop;
                    if (sp_spec != 0) sp_spec <= sp_spec - 1'b1;
                end
            end
        end
    end endgenerate
endmodule
