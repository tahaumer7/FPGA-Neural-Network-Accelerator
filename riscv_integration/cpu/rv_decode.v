// rv_decode.v - RV32I instruction decoder: immediate + control signals.
// Shared by the single-cycle and pipelined cores so both execute the
// exact same ISA semantics.
`include "rv32i_defs.vh"

module rv_decode (
    input  wire [31:0] inst,
    output reg  [31:0] imm,
    output wire [4:0]  rs1,
    output wire [4:0]  rs2,
    output wire [4:0]  rd,
    output reg         uses_rs1,
    output reg         uses_rs2,
    output reg         reg_we,      // writes rd (rd==0 filtered later)
    output reg  [1:0]  a_sel,
    output reg         b_imm,       // ALU operand B = immediate
    output reg  [3:0]  alu_op,
    output reg  [1:0]  wb_sel,
    output reg         mem_rd,
    output reg         mem_wr,
    output wire [2:0]  funct3,      // load/store size + branch condition
    output reg  [2:0]  cf,          // control-flow class
    output reg         illegal,     // illegal / ECALL / EBREAK -> trap
    output reg         is_system
);
    wire [6:0] opcode = inst[6:0];
    wire [6:0] funct7 = inst[31:25];
    assign funct3 = inst[14:12];
    assign rd  = inst[11:7];
    assign rs1 = inst[19:15];
    assign rs2 = inst[24:20];

    wire [31:0] imm_i = {{20{inst[31]}}, inst[31:20]};
    wire [31:0] imm_s = {{20{inst[31]}}, inst[31:25], inst[11:7]};
    wire [31:0] imm_b = {{19{inst[31]}}, inst[31], inst[7], inst[30:25], inst[11:8], 1'b0};
    wire [31:0] imm_u = {inst[31:12], 12'd0};
    wire [31:0] imm_j = {{11{inst[31]}}, inst[31], inst[19:12], inst[20], inst[30:21], 1'b0};

    wire rd_link  = (rd  == 5'd1) || (rd  == 5'd5);
    wire rs1_link = (rs1 == 5'd1) || (rs1 == 5'd5);

    // ALU op for OP / OP-IMM
    reg [3:0] arith_op;
    always @(*) begin
        case (funct3)
            3'b000: arith_op = (opcode == `OP_REG && funct7[5]) ? `ALU_SUB : `ALU_ADD;
            3'b001: arith_op = `ALU_SLL;
            3'b010: arith_op = `ALU_SLT;
            3'b011: arith_op = `ALU_SLTU;
            3'b100: arith_op = `ALU_XOR;
            3'b101: arith_op = funct7[5] ? `ALU_SRA : `ALU_SRL;
            3'b110: arith_op = `ALU_OR;
            default: arith_op = `ALU_AND;
        endcase
    end

    always @(*) begin
        imm = 32'd0; uses_rs1 = 1'b0; uses_rs2 = 1'b0; reg_we = 1'b0;
        a_sel = `A_RS1; b_imm = 1'b0; alu_op = `ALU_ADD; wb_sel = `WB_ALU;
        mem_rd = 1'b0; mem_wr = 1'b0; cf = `CF_NONE; illegal = 1'b0; is_system = 1'b0;
        case (opcode)
            `OP_LUI:   begin imm = imm_u; reg_we = 1; a_sel = `A_ZERO; b_imm = 1; alu_op = `ALU_PASSB; end
            `OP_AUIPC: begin imm = imm_u; reg_we = 1; a_sel = `A_PC;   b_imm = 1; end
            `OP_JAL:   begin imm = imm_j; reg_we = 1; wb_sel = `WB_PC4;
                             cf = rd_link ? `CF_CALL : `CF_JAL; end
            `OP_JALR:  begin imm = imm_i; reg_we = 1; wb_sel = `WB_PC4; uses_rs1 = 1; b_imm = 1;
                             illegal = (funct3 != 3'b000);
                             cf = rd_link ? `CF_CALL :
                                  (rd == 5'd0 && rs1_link && imm_i == 32'd0) ? `CF_RET : `CF_JALR; end
            `OP_BRANCH:begin imm = imm_b; uses_rs1 = 1; uses_rs2 = 1; cf = `CF_BRANCH;
                             illegal = (funct3 == 3'b010) || (funct3 == 3'b011); end
            `OP_LOAD:  begin imm = imm_i; reg_we = 1; uses_rs1 = 1; b_imm = 1; mem_rd = 1; wb_sel = `WB_MEM;
                             illegal = (funct3 == 3'b011) || (funct3 == 3'b110) || (funct3 == 3'b111); end
            `OP_STORE: begin imm = imm_s; uses_rs1 = 1; uses_rs2 = 1; b_imm = 1; mem_wr = 1;
                             illegal = (funct3 > 3'b010); end
            `OP_IMM:   begin imm = imm_i; reg_we = 1; uses_rs1 = 1; b_imm = 1; alu_op = arith_op;
                             if (funct3 == 3'b001) illegal = (funct7 != 7'd0);
                             if (funct3 == 3'b101) illegal = (funct7 != 7'd0) && (funct7 != 7'b0100000);
                       end
            `OP_REG:   begin reg_we = 1; uses_rs1 = 1; uses_rs2 = 1; alu_op = arith_op;
                             illegal = !((funct7 == 7'd0) ||
                                         (funct7 == 7'b0100000 && (funct3 == 3'b000 || funct3 == 3'b101))); end
            `OP_FENCE: begin /* FENCE is a no-op on this in-order, single-hart core */ end
            `OP_SYSTEM:begin is_system = 1; illegal = 1; end   // ECALL / EBREAK -> trap/halt
            default:   begin illegal = 1; end
        endcase
        // There is no SUBI: ADDI with imm[10] set is still ADDI
        if (opcode == `OP_IMM && funct3 == 3'b000) alu_op = `ALU_ADD;
    end
endmodule
