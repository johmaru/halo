"""Hard holdout seeds: jump-table dense switches and multi-state parsers (6 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

# 1. hj_bytecode_vm_exec
_HJ_VM_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t hj_bytecode_vm_exec(const uint8_t *prog, size_t len, int32_t *regs_out) {
    int32_t regs[4] = {0, 0, 0, 0};
    if (prog == NULL || len == 0U) {
        return -1;
    }
    size_t pc = 0U;
    uint32_t steps = 0U;
    uint8_t halted = 0U;
    while (pc < len && steps < 256U && halted == 0U) {
        uint8_t op = prog[pc++];
        steps += 1U;
        switch (op) {
        case 0U: {
            if (pc + 1U >= len) {
                halted = 2U;
                break;
            }
            uint8_t r = prog[pc++] & 3U;
            int8_t imm = (int8_t)prog[pc++];
            regs[r] = (int32_t)imm;
            break;
        }
        case 1U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            regs[p & 3U] = (int32_t)((uint32_t)regs[p & 3U] + (uint32_t)regs[(p >> 2U) & 3U]);
            break;
        }
        case 2U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            regs[p & 3U] = (int32_t)((uint32_t)regs[p & 3U] - (uint32_t)regs[(p >> 2U) & 3U]);
            break;
        }
        case 3U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            regs[p & 3U] ^= regs[(p >> 2U) & 3U];
            break;
        }
        case 4U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            uint8_t sh = (uint8_t)((p >> 2U) & 15U);
            regs[p & 3U] = (int32_t)((uint32_t)regs[p & 3U] << sh);
            break;
        }
        case 5U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            uint8_t sh = (uint8_t)((p >> 2U) & 15U);
            regs[p & 3U] = (int32_t)((uint32_t)regs[p & 3U] >> sh);
            break;
        }
        case 6U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            size_t target = (size_t)prog[pc++];
            if (target >= len) {
                halted = 2U;
                break;
            }
            pc = target;
            break;
        }
        case 7U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            size_t target = (size_t)prog[pc++];
            if (regs[0] == 0) {
                if (target >= len) {
                    halted = 2U;
                    break;
                }
                pc = target;
            }
            break;
        }
        case 8U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            size_t target = (size_t)prog[pc++];
            if (regs[0] != 0) {
                if (target >= len) {
                    halted = 2U;
                    break;
                }
                pc = target;
            }
            break;
        }
        case 9U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            regs[3] = (regs[p & 3U] < regs[(p >> 2U) & 3U]) ? 1 : 0;
            break;
        }
        case 10U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            uint8_t a = p & 3U;
            uint8_t b = (p >> 2U) & 3U;
            int32_t t = regs[a];
            regs[a] = regs[b];
            regs[b] = t;
            break;
        }
        case 11U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t p = prog[pc++];
            uint32_t prod = (uint32_t)regs[p & 3U] * (uint32_t)regs[(p >> 2U) & 3U];
            regs[p & 3U] = (int32_t)prod;
            break;
        }
        case 12U: {
            if (pc >= len) {
                halted = 2U;
                break;
            }
            uint8_t r = prog[pc++] & 3U;
            uint32_t v = (uint32_t)regs[r];
            regs[r] = (int32_t)((v << 7U) | (v >> 25U));
            break;
        }
        case 13U:
            halted = 1U;
            break;
        default:
            halted = 2U;
            break;
        }
    }
    if (regs_out != NULL) {
        for (size_t i = 0U; i < 4U; i++) {
            regs_out[i] = regs[i];
        }
    }
    if (halted == 2U) {
        return -2;
    }
    return regs[0];
}
"""

_HJ_VM_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t hj_bytecode_vm_exec(const uint8_t *prog, size_t len, int32_t *regs_out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int32_t regs[4] = {0, 0, 0, 0};
    /* Loop sum 5+4+3+2+1 = 15 in r1 using r0 counter */
    const uint8_t p1[16] = {
        0U, 0U, 5U,
        0U, 1U, 0U,
        0U, 2U, 1U,
        1U, 1U,
        2U, 8U,
        8U, 9U,
        13U,
    };
    HALO_CHECK(hj_bytecode_vm_exec(p1, 16U, regs) == 0 && regs[1] == 15);
    /* r0=3, r1=4 -> r0*=r1 (12), r0<<=2 (48), r3=(r1<r0)=1, swap(r0,r3) -> r0=1, r3=48 */
    const uint8_t p2[17] = {
        0U, 0U, 3U,
        0U, 1U, 4U,
        11U, 4U,
        4U, 8U,
        9U, 1U,
        10U, 12U,
        3U, 8U,
        13U,
    };
    /* Wait: p2: before 3U (XOR r0 ^= r2 [r2=0]), r0=1 and r3=48 -> after XOR r0=1, r3=48! */
    HALO_CHECK(hj_bytecode_vm_exec(p2, 17U, regs) == 1 && regs[0] == 1 && regs[3] == 48);
    const uint8_t p_rot[8] = {0U, 0U, 1U, 12U, 0U, 5U, 12U, 13U};
    HALO_CHECK(hj_bytecode_vm_exec(p_rot, 8U, regs) == 16 && regs[0] == 16);
    const uint8_t p_jz[7] = {0U, 0U, 0U, 7U, 5U, 13U, 13U};
    HALO_CHECK(hj_bytecode_vm_exec(p_jz, 7U, NULL) == 0);
    const uint8_t p_err[2] = {25U, 13U};
    HALO_CHECK(hj_bytecode_vm_exec(p_err, 2U, regs) == -2);
    HALO_CHECK(hj_bytecode_vm_exec(NULL, 4U, regs) == -1);
    HALO_TEST_FINISH();
}
"""

# 2. hj_tlv_frame_parser
_HJ_TLV_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hj_tlv_frame_parser(
    const uint8_t *stream,
    size_t len,
    uint8_t *out_payload,
    size_t out_cap,
    uint32_t *out_info
) {
    uint8_t state = 0U;
    uint8_t flags = 0U;
    uint8_t rem = 0U;
    uint8_t cksum = 0U;
    uint16_t tag = 0U;
    uint32_t frames = 0U;
    uint32_t errs = 0U;
    size_t written = 0U;
    uint32_t acc_crc = UINT32_C(0x811C9DC5);
    if (stream != NULL) {
        for (size_t i = 0U; i < len; i++) {
            uint8_t b = stream[i];
            switch (state) {
            case 0U:
                if (b == 0xAAU) {
                    state = 1U;
                }
                break;
            case 1U:
                state = (b == 0x55U) ? 2U : 9U;
                break;
            case 2U:
                flags = b;
                cksum = b;
                state = 3U;
                break;
            case 3U:
                tag = (uint16_t)b;
                cksum ^= b;
                state = 4U;
                break;
            case 4U:
                tag |= (uint16_t)((uint16_t)b << 8U);
                cksum ^= b;
                state = 5U;
                break;
            case 5U:
                rem = b;
                cksum ^= b;
                state = (rem == 0U) ? 7U : 6U;
                break;
            case 6U:
                cksum ^= b;
                if (out_payload != NULL && written < out_cap) {
                    out_payload[written++] = (uint8_t)(b ^ (flags & 0x0FU));
                }
                acc_crc = (acc_crc ^ (uint32_t)b ^ (uint32_t)tag) * UINT32_C(16777619);
                rem--;
                if (rem == 0U) {
                    state = 7U;
                }
                break;
            case 7U:
                if (b == cksum) {
                    state = 8U;
                } else {
                    errs += 1U;
                    state = 9U;
                }
                break;
            case 8U:
                if (b == 0xEEU) {
                    frames += 1U;
                    acc_crc ^= (uint32_t)tag << 16U;
                } else {
                    errs += 1U;
                }
                state = 0U;
                break;
            case 9U:
                errs += 1U;
                state = (b == 0xAAU) ? 1U : 0U;
                break;
            default:
                state = 0U;
                break;
            }
        }
    }
    if (out_info != NULL) {
        out_info[0] = frames;
        out_info[1] = (uint32_t)written;
        out_info[2] = errs;
    }
    return acc_crc;
}
"""

_HJ_TLV_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hj_tlv_frame_parser(
    const uint8_t *stream,
    size_t len,
    uint8_t *out_payload,
    size_t out_cap,
    uint32_t *out_info
);

static uint32_t ref_tlv(
    const uint8_t *stream,
    size_t len,
    uint8_t *out_payload,
    size_t out_cap,
    uint32_t *out_info
) {
    uint8_t state = 0U, flags = 0U, rem = 0U, cksum = 0U;
    uint16_t tag = 0U;
    uint32_t frames = 0U, errs = 0U;
    size_t written = 0U;
    uint32_t acc_crc = UINT32_C(0x811C9DC5);
    if (stream != NULL) {
        for (size_t i = 0U; i < len; i++) {
            uint8_t b = stream[i];
            switch (state) {
            case 0U:
                if (b == 0xAAU) {
                    state = 1U;
                }
                break;
            case 1U:
                state = (b == 0x55U) ? 2U : 9U;
                break;
            case 2U:
                flags = b;
                cksum = b;
                state = 3U;
                break;
            case 3U:
                tag = (uint16_t)b;
                cksum ^= b;
                state = 4U;
                break;
            case 4U:
                tag |= (uint16_t)((uint16_t)b << 8U);
                cksum ^= b;
                state = 5U;
                break;
            case 5U:
                rem = b;
                cksum ^= b;
                state = (rem == 0U) ? 7U : 6U;
                break;
            case 6U:
                cksum ^= b;
                if (out_payload != NULL && written < out_cap) {
                    out_payload[written++] = (uint8_t)(b ^ (flags & 0x0FU));
                }
                acc_crc = (acc_crc ^ (uint32_t)b ^ (uint32_t)tag) * UINT32_C(16777619);
                rem--;
                if (rem == 0U) {
                    state = 7U;
                }
                break;
            case 7U:
                if (b == cksum) {
                    state = 8U;
                } else {
                    errs += 1U;
                    state = 9U;
                }
                break;
            case 8U:
                if (b == 0xEEU) {
                    frames += 1U;
                    acc_crc ^= (uint32_t)tag << 16U;
                } else {
                    errs += 1U;
                }
                state = 0U;
                break;
            case 9U:
                errs += 1U;
                state = (b == 0xAAU) ? 1U : 0U;
                break;
            default:
                state = 0U;
                break;
            }
        }
    }
    if (out_info != NULL) {
        out_info[0] = frames;
        out_info[1] = (uint32_t)written;
        out_info[2] = errs;
    }
    return acc_crc;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    /* Frame 1: AA 55 | flag=03 tag=0102 len=02 | payload=10 20 | ck=(3^1^2^2^10^20)=32 | EE */
    /* Wait: 0x03 ^ 0x02 ^ 0x01 ^ 0x02 ^ 0x10 ^ 0x20 = 0x32 */
    const uint8_t pkt[20] = {
        0x00U, 0xAAU, 0x55U, 0x03U, 0x02U, 0x01U, 0x02U, 0x10U, 0x20U, 0x32U, 0xEEU,
        0xAAU, 0x55U, 0x00U, 0x04U, 0x00U, 0x00U, 0xFFU, 0x00U, 0xEEU,
    };
    uint8_t got_buf[16], exp_buf[16];
    uint32_t got_info[3], exp_info[3];
    uint32_t gc = hj_tlv_frame_parser(pkt, 20U, got_buf, 16U, got_info);
    uint32_t ec = ref_tlv(pkt, 20U, exp_buf, 16U, exp_info);
    HALO_CHECK(gc == ec);
    HALO_CHECK(
        got_info[0] == exp_info[0] && got_info[1] == exp_info[1] &&
        got_info[2] == exp_info[2]
    );
    HALO_CHECK(got_buf[0] == 0x13U && got_buf[1] == 0x23U);
    HALO_CHECK(hj_tlv_frame_parser(pkt, 11U, got_buf, 1U, got_info) ==
               ref_tlv(pkt, 11U, exp_buf, 1U, exp_info) && got_info[1] == 1U);
    HALO_CHECK(hj_tlv_frame_parser(pkt, 0U, got_buf, 16U, got_info) == UINT32_C(0x811C9DC5));
    HALO_CHECK(hj_tlv_frame_parser(NULL, 5U, NULL, 0U, NULL) == UINT32_C(0x811C9DC5));
    HALO_TEST_FINISH();
}
"""

# 3. hj_escape_lexer_fsm
_HJ_LEXER_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t hj_escape_lexer_fsm(const uint8_t *src, size_t len, uint32_t *counts) {
    uint32_t idents = 0U;
    uint32_t nums = 0U;
    uint32_t strs = 0U;
    uint32_t comms = 0U;
    uint8_t st = 0U;
    if (src == NULL) {
        return -1;
    }
    for (size_t i = 0U; i < len; i++) {
        uint8_t c = src[i];
        switch (st) {
        case 0U:
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
                idents++;
                st = 1U;
            } else if (c == '0') {
                nums++;
                st = 2U;
            } else if (c >= '1' && c <= '9') {
                nums++;
                st = 3U;
            } else if (c == '"') {
                strs++;
                st = 4U;
            } else if (c == '/') {
                st = 6U;
            } else if (c == ' ' || c == '\\t' || c == '\\n') {
                st = 0U;
            } else {
                st = 9U;
            }
            break;
        case 1U:
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_')) {
                st = 0U;
                i--;
            }
            break;
        case 2U:
            st = (c == 'x' || c == 'X') ? 3U : ((c >= '0' && c <= '9') ? 3U : 0U);
            if (st == 0U) {
                i--;
            }
            break;
        case 3U:
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                  (c >= 'A' && c <= 'F'))) {
                st = 0U;
                i--;
            }
            break;
        case 4U:
            if (c == '\\\\') {
                st = 5U;
            } else if (c == '"') {
                st = 0U;
            }
            break;
        case 5U:
            st = (c == 'u') ? 10U : 4U;
            break;
        case 6U:
            if (c == '/') {
                comms++;
                st = 7U;
            } else if (c == '*') {
                comms++;
                st = 8U;
            } else {
                st = 9U;
            }
            break;
        case 7U:
            if (c == '\\n') {
                st = 0U;
            }
            break;
        case 8U:
            if (c == '*') {
                st = 11U;
            }
            break;
        case 9U:
            st = (c == ' ' || c == '\\n') ? 0U : 9U;
            break;
        case 10U:
            st = 4U;
            break;
        case 11U:
            st = (c == '/') ? 0U : ((c == '*') ? 11U : 8U);
            break;
        default:
            st = 9U;
            break;
        }
    }
    if (counts != NULL) {
        counts[0] = idents;
        counts[1] = nums;
        counts[2] = strs;
        counts[3] = comms;
    }
    if (st == 4U || st == 5U || st == 8U || st == 9U || st == 11U) {
        return 1;
    }
    return 0;
}
"""

_HJ_LEXER_H = r"""\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern int32_t hj_escape_lexer_fsm(const uint8_t *src, size_t len, uint32_t *counts);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t cnt[4] = {0U, 0U, 0U, 0U};
    const char *s1 = "foo 0x1A \"hi\\n\\u00\" /*c*/ // line\n bar 42";
    HALO_CHECK(hj_escape_lexer_fsm((const uint8_t *)s1, strlen(s1), cnt) == 0);
    HALO_CHECK(cnt[0] == 2U && cnt[1] == 2U && cnt[2] == 1U && cnt[3] == 2U);
    const char *s2 = "\"unclosed";
    HALO_CHECK(hj_escape_lexer_fsm((const uint8_t *)s2, strlen(s2), cnt) == 1 && cnt[2] == 1U);
    const char *s3 = "/* open comment";
    HALO_CHECK(hj_escape_lexer_fsm((const uint8_t *)s3, strlen(s3), NULL) == 1);
    HALO_CHECK(hj_escape_lexer_fsm((const uint8_t *)"   ", 3U, cnt) == 0 && cnt[0] == 0U);
    HALO_CHECK(hj_escape_lexer_fsm(NULL, 5U, cnt) == -1);
    HALO_TEST_FINISH();
}
"""

# 4. hj_packet_router_action
_HJ_ROUTER_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t hj_packet_router_action(const uint8_t *cmds, size_t len, uint32_t *state) {
    if (state == NULL) {
        return -1;
    }
    if (cmds == NULL || len == 0U) {
        return 0;
    }
    int32_t delta = 0;
    for (size_t i = 0U; i < len; i++) {
        uint8_t c = cmds[i];
        switch (c) {
        case 0U:
            state[0] += 1U;
            delta += 1;
            break;
        case 1U:
            state[1] = (state[1] > 0U) ? (state[1] - 1U) : 0U;
            delta -= 1;
            break;
        case 2U:
            state[2] += 16U;
            delta += 4;
            break;
        case 3U:
            if (state[2] >= 8U) {
                state[2] -= 8U;
                delta += 2;
            }
            break;
        case 4U:
            state[3] ^= UINT32_C(0xA5A50001);
            delta += 3;
            break;
        case 5U:
            state[4] = (state[4] << 1U) | (state[4] >> 31U);
            delta += 5;
            break;
        case 6U:
            state[5] += state[0] + 3U;
            delta += 6;
            break;
        case 7U:
            if (state[1] < state[2]) {
                state[1] += 4U;
                delta += 7;
            } else {
                delta -= 2;
            }
            break;
        case 8U:
            state[0] = (state[0] * 3U) ^ state[3];
            delta += 8;
            break;
        case 9U:
            state[4] &= UINT32_C(0x00FFFFFF);
            state[5] >>= 1U;
            delta -= 3;
            break;
        case 10U:
            state[2] = (state[2] < 256U) ? 256U : state[2];
            delta += 10;
            break;
        case 11U:
            for (size_t k = 0U; k < 4U; k++) {
                state[k] ^= state[4];
            }
            delta += 11;
            break;
        default:
            delta -= 10;
            break;
        }
    }
    return delta;
}
"""

_HJ_ROUTER_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern int32_t hj_packet_router_action(const uint8_t *cmds, size_t len, uint32_t *state);

static int32_t ref_router(const uint8_t *cmds, size_t len, uint32_t *state) {
    if (state == NULL) {
        return -1;
    }
    if (cmds == NULL || len == 0U) {
        return 0;
    }
    int32_t delta = 0;
    for (size_t i = 0U; i < len; i++) {
        uint8_t c = cmds[i];
        switch (c) {
        case 0U:
            state[0] += 1U;
            delta += 1;
            break;
        case 1U:
            state[1] = (state[1] > 0U) ? (state[1] - 1U) : 0U;
            delta -= 1;
            break;
        case 2U:
            state[2] += 16U;
            delta += 4;
            break;
        case 3U:
            if (state[2] >= 8U) {
                state[2] -= 8U;
                delta += 2;
            }
            break;
        case 4U:
            state[3] ^= UINT32_C(0xA5A50001);
            delta += 3;
            break;
        case 5U:
            state[4] = (state[4] << 1U) | (state[4] >> 31U);
            delta += 5;
            break;
        case 6U:
            state[5] += state[0] + 3U;
            delta += 6;
            break;
        case 7U:
            if (state[1] < state[2]) {
                state[1] += 4U;
                delta += 7;
            } else {
                delta -= 2;
            }
            break;
        case 8U:
            state[0] = (state[0] * 3U) ^ state[3];
            delta += 8;
            break;
        case 9U:
            state[4] &= UINT32_C(0x00FFFFFF);
            state[5] >>= 1U;
            delta -= 3;
            break;
        case 10U:
            state[2] = (state[2] < 256U) ? 256U : state[2];
            delta += 10;
            break;
        case 11U:
            for (size_t k = 0U; k < 4U; k++) {
                state[k] ^= state[4];
            }
            delta += 11;
            break;
        default:
            delta -= 10;
            break;
        }
    }
    return delta;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t init_st[6] = {10U, 2U, 4U, 0x11112222U, 0x80000003U, 50U};
    uint32_t sa[6], sb[6];
    const uint8_t cmds1[14] = {0U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 1U, 99U, 7U};
    memcpy(sa, init_st, sizeof(sa));
    memcpy(sb, init_st, sizeof(sb));
    HALO_CHECK(hj_packet_router_action(cmds1, 14U, sa) == ref_router(cmds1, 14U, sb));
    HALO_CHECK(memcmp(sa, sb, sizeof(sa)) == 0);
    const uint8_t cmds2[4] = {1U, 1U, 1U, 3U};
    uint32_t z1[6] = {0}, z2[6] = {0};
    HALO_CHECK(hj_packet_router_action(cmds2, 4U, z1) == ref_router(cmds2, 4U, z2));
    HALO_CHECK(memcmp(z1, z2, sizeof(z1)) == 0);
    HALO_CHECK(hj_packet_router_action(NULL, 4U, z1) == 0);
    HALO_CHECK(hj_packet_router_action(cmds1, 4U, NULL) == -1);
    HALO_TEST_FINISH();
}
"""

# 5. hj_rpn_opcode_stream
_HJ_RPN_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t hj_rpn_opcode_stream(const uint8_t *code, size_t len, int32_t *out_top) {
    if (code == NULL || len == 0U) {
        return -1;
    }
    int32_t stk[16];
    size_t sp = 0U;
    size_t pc = 0U;
    while (pc < len) {
        uint8_t op = code[pc++];
        switch (op) {
        case 0U:
            if (pc >= len || sp >= 16U) {
                return -2;
            }
            stk[sp++] = (int32_t)(int8_t)code[pc++];
            break;
        case 1U:
            if (pc + 1U >= len || sp >= 16U) {
                return -2;
            }
            stk[sp++] = (int32_t)(((uint32_t)code[pc] << 8U) | (uint32_t)code[pc + 1U]);
            pc += 2U;
            break;
        case 2U:
            if (sp == 0U || sp >= 16U) {
                return -2;
            }
            stk[sp] = stk[sp - 1U];
            sp++;
            break;
        case 3U: {
            if (sp < 2U) {
                return -2;
            }
            int32_t t = stk[sp - 1U];
            stk[sp - 1U] = stk[sp - 2U];
            stk[sp - 2U] = t;
            break;
        }
        case 4U:
            if (sp == 0U) {
                return -2;
            }
            sp--;
            break;
        case 5U:
            if (sp < 2U) {
                return -2;
            }
            stk[sp - 2U] = (int32_t)((uint32_t)stk[sp - 2U] + (uint32_t)stk[sp - 1U]);
            sp--;
            break;
        case 6U:
            if (sp < 2U) {
                return -2;
            }
            stk[sp - 2U] = (int32_t)((uint32_t)stk[sp - 2U] - (uint32_t)stk[sp - 1U]);
            sp--;
            break;
        case 7U:
            if (sp < 2U) {
                return -2;
            }
            stk[sp - 2U] = (int32_t)((uint32_t)stk[sp - 2U] * (uint32_t)stk[sp - 1U]);
            sp--;
            break;
        case 8U:
            if (sp < 2U) {
                return -2;
            }
            stk[sp - 2U] &= stk[sp - 1U];
            sp--;
            break;
        case 9U:
            if (sp < 2U) {
                return -2;
            }
            stk[sp - 2U] |= stk[sp - 1U];
            sp--;
            break;
        case 10U:
            if (sp < 2U) {
                return -2;
            }
            stk[sp - 2U] ^= stk[sp - 1U];
            sp--;
            break;
        case 11U:
            if (sp == 0U) {
                return -2;
            }
            stk[sp - 1U] = (int32_t)(0U - (uint32_t)stk[sp - 1U]);
            break;
        case 12U: {
            if (sp == 0U) {
                return -2;
            }
            int32_t v = stk[sp - 1U];
            stk[sp - 1U] = (v < 0) ? ((v == INT32_MIN) ? INT32_MAX : -v) : v;
            break;
        }
        case 13U: {
            if (sp < 3U) {
                return -2;
            }
            int32_t a = stk[sp - 3U];
            stk[sp - 3U] = stk[sp - 2U];
            stk[sp - 2U] = stk[sp - 1U];
            stk[sp - 1U] = a;
            break;
        }
        default:
            return -3;
        }
    }
    if (sp == 0U) {
        return -2;
    }
    if (out_top != NULL) {
        *out_top = stk[sp - 1U];
    }
    return 0;
}
"""

_HJ_RPN_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t hj_rpn_opcode_stream(const uint8_t *code, size_t len, int32_t *out_top);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int32_t top = 0;
    /* push 10 -> [10]; dup -> [10,10]; push 3 -> [10,10,3]; sub -> [10,7];
     * mul -> [70]; push -5 -> [70,-5]; abs -> [70,5]; add -> [75]
     */
    const uint8_t c1[11] = {0U, 10U, 2U, 0U, 3U, 6U, 7U, 0U, 0xFBU, 12U, 5U};
    HALO_CHECK(hj_rpn_opcode_stream(c1, 11U, &top) == 0 && top == 75);
    /* push_u16 0x0102=258, push 0x0F, and=2, push 0x10, or=18, push 3, xor=17, neg=-17 */
    const uint8_t c2b[13] = {1U, 1U, 2U, 0U, 0x0FU, 8U, 0U, 0x10U, 9U, 0U, 3U, 10U, 11U};
    HALO_CHECK(hj_rpn_opcode_stream(c2b, 13U, &top) == 0 && top == -17);
    /* push 1, push 2, push 3, rot3 -> [2, 3, 1], swap -> [2, 1, 3], drop -> [2, 1] -> top=1 */
    const uint8_t c3[9] = {0U, 1U, 0U, 2U, 0U, 3U, 13U, 3U, 4U};
    HALO_CHECK(hj_rpn_opcode_stream(c3, 9U, &top) == 0 && top == 1);
    const uint8_t c_und[2] = {0U, 1U};
    HALO_CHECK(hj_rpn_opcode_stream(c_und, 2U, NULL) == 0);
    const uint8_t c_fail[3] = {0U, 5U, 99U};
    HALO_CHECK(hj_rpn_opcode_stream(c_fail, 3U, &top) == -3);
    const uint8_t c_empty_stk[3] = {0U, 5U, 4U};
    HALO_CHECK(hj_rpn_opcode_stream(c_empty_stk, 3U, &top) == -2);
    HALO_TEST_FINISH();
}
"""

# 6. hj_protocol_handshake_fsm
_HJ_HANDSHAKE_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t hj_protocol_handshake_fsm(
    const uint8_t *ev_types,
    const uint8_t *ev_args,
    size_t count,
    uint32_t *session_out
) {
    uint32_t state = 0U;
    uint32_t key_acc = UINT32_C(0x13572468);
    uint32_t transitions = 0U;
    uint8_t retries = 0U;
    if (ev_types == NULL || ev_args == NULL) {
        return -1;
    }
    for (size_t i = 0U; i < count; i++) {
        uint8_t ev = ev_types[i];
        uint8_t arg = ev_args[i];
        transitions += 1U;
        switch (state) {
        case 0U:
            if (ev == 1U && arg >= 2U) {
                key_acc ^= (uint32_t)arg;
                state = 1U;
            } else {
                state = 10U;
            }
            break;
        case 1U:
            if (ev == 2U) {
                key_acc = (key_acc << 5U) ^ (uint32_t)arg;
                state = 2U;
            } else if (ev == 9U) {
                state = 0U;
            } else {
                retries++;
                state = (retries > 2U) ? 9U : 1U;
            }
            break;
        case 2U:
            if (ev == 3U && (arg & 1U) == 0U) {
                key_acc += (uint32_t)arg * 17U;
                state = 3U;
            } else {
                state = 4U;
            }
            break;
        case 3U:
            if (ev == 4U) {
                key_acc ^= UINT32_C(0xCAFE0001) + (uint32_t)arg;
                state = 5U;
            } else {
                state = 10U;
            }
            break;
        case 4U:
            if (ev == 3U) {
                key_acc += 99U;
                state = 3U;
            } else {
                retries++;
                state = (retries > 2U) ? 9U : 2U;
            }
            break;
        case 5U:
            if (ev == 5U && arg == (uint8_t)(key_acc & 0xFFU)) {
                state = 6U;
            } else if (ev == 5U) {
                retries++;
                state = (retries > 2U) ? 9U : 4U;
            } else {
                state = 10U;
            }
            break;
        case 6U:
            if (ev == 6U) {
                key_acc ^= (key_acc >> 13U) ^ (uint32_t)arg;
                state = 7U;
            } else if (ev == 8U) {
                state = 8U;
            } else {
                state = 10U;
            }
            break;
        case 7U:
            if (ev == 7U) {
                key_acc += (uint32_t)arg;
            } else if (ev == 8U) {
                state = 8U;
            } else {
                state = 10U;
            }
            break;
        case 8U:
            if (ev == 1U) {
                retries = 0U;
                state = 1U;
            }
            break;
        case 9U:
            break;
        case 10U:
            if (ev == 9U) {
                retries = 0U;
                state = 0U;
            }
            break;
        default:
            state = 10U;
            break;
        }
    }
    if (session_out != NULL) {
        session_out[0] = state;
        session_out[1] = key_acc;
        session_out[2] = transitions;
    }
    if (state == 7U || state == 8U) {
        return 1;
    }
    if (state == 9U) {
        return -2;
    }
    return 0;
}
"""

_HJ_HANDSHAKE_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t hj_protocol_handshake_fsm(
    const uint8_t *ev_types,
    const uint8_t *ev_args,
    size_t count,
    uint32_t *session_out
);

static int32_t ref_handshake(
    const uint8_t *ev_types,
    const uint8_t *ev_args,
    size_t count,
    uint32_t *session_out
) {
    uint32_t state = 0U;
    uint32_t key_acc = UINT32_C(0x13572468);
    uint32_t transitions = 0U;
    uint8_t retries = 0U;
    if (ev_types == NULL || ev_args == NULL) {
        return -1;
    }
    for (size_t i = 0U; i < count; i++) {
        uint8_t ev = ev_types[i];
        uint8_t arg = ev_args[i];
        transitions += 1U;
        switch (state) {
        case 0U:
            if (ev == 1U && arg >= 2U) {
                key_acc ^= (uint32_t)arg;
                state = 1U;
            } else {
                state = 10U;
            }
            break;
        case 1U:
            if (ev == 2U) {
                key_acc = (key_acc << 5U) ^ (uint32_t)arg;
                state = 2U;
            } else if (ev == 9U) {
                state = 0U;
            } else {
                retries++;
                state = (retries > 2U) ? 9U : 1U;
            }
            break;
        case 2U:
            if (ev == 3U && (arg & 1U) == 0U) {
                key_acc += (uint32_t)arg * 17U;
                state = 3U;
            } else {
                state = 4U;
            }
            break;
        case 3U:
            if (ev == 4U) {
                key_acc ^= UINT32_C(0xCAFE0001) + (uint32_t)arg;
                state = 5U;
            } else {
                state = 10U;
            }
            break;
        case 4U:
            if (ev == 3U) {
                key_acc += 99U;
                state = 3U;
            } else {
                retries++;
                state = (retries > 2U) ? 9U : 2U;
            }
            break;
        case 5U:
            if (ev == 5U && arg == (uint8_t)(key_acc & 0xFFU)) {
                state = 6U;
            } else if (ev == 5U) {
                retries++;
                state = (retries > 2U) ? 9U : 4U;
            } else {
                state = 10U;
            }
            break;
        case 6U:
            if (ev == 6U) {
                key_acc ^= (key_acc >> 13U) ^ (uint32_t)arg;
                state = 7U;
            } else if (ev == 8U) {
                state = 8U;
            } else {
                state = 10U;
            }
            break;
        case 7U:
            if (ev == 7U) {
                key_acc += (uint32_t)arg;
            } else if (ev == 8U) {
                state = 8U;
            } else {
                state = 10U;
            }
            break;
        case 8U:
            if (ev == 1U) {
                retries = 0U;
                state = 1U;
            }
            break;
        case 9U:
            break;
        case 10U:
            if (ev == 9U) {
                retries = 0U;
                state = 0U;
            }
            break;
        default:
            state = 10U;
            break;
        }
    }
    if (session_out != NULL) {
        session_out[0] = state;
        session_out[1] = key_acc;
        session_out[2] = transitions;
    }
    if (state == 7U || state == 8U) {
        return 1;
    }
    if (state == 9U) {
        return -2;
    }
    return 0;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t ev1[7] = {1U, 2U, 3U, 4U, 5U, 6U, 7U};
    /* Compute matching byte at step 5 cleanly via ref first check */
    const uint8_t ag1_raw[7] = {2U, 7U, 4U, 5U, 0U, 9U, 11U};
    uint32_t ka = ((UINT32_C(0x13572468) ^ 2U) << 5U) ^ 7U;
    ka += 4U * 17U;
    ka ^= UINT32_C(0xCAFE0001) + 5U;
    uint8_t ag1[7];
    for (size_t i = 0U; i < 7U; i++) {
        ag1[i] = ag1_raw[i];
    }
    ag1[4] = (uint8_t)(ka & 0xFFU);

    uint32_t sa[3], sb[3];
    HALO_CHECK(
        hj_protocol_handshake_fsm(ev1, ag1, 7U, sa) == ref_handshake(ev1, ag1, 7U, sb) &&
        sa[0] == 7U && sa[1] == sb[1] && sa[2] == sb[2]
    );
    const uint8_t ev_lock[4] = {1U, 99U, 99U, 99U};
    const uint8_t ag_lock[4] = {2U, 0U, 0U, 0U};
    HALO_CHECK(hj_protocol_handshake_fsm(ev_lock, ag_lock, 4U, sa) == -2 && sa[0] == 9U);
    const uint8_t ev_rec[4] = {0U, 9U, 1U, 2U};
    const uint8_t ag_rec[4] = {0U, 0U, 3U, 1U};
    HALO_CHECK(
        hj_protocol_handshake_fsm(ev_rec, ag_rec, 4U, sa) ==
        ref_handshake(ev_rec, ag_rec, 4U, sb) && sa[0] == 2U
    );
    const uint8_t ev_alt[5] = {1U, 2U, 7U, 3U, 4U};
    const uint8_t ag_alt[5] = {2U, 1U, 1U, 1U, 2U};
    HALO_CHECK(
        hj_protocol_handshake_fsm(ev_alt, ag_alt, 5U, sa) ==
        ref_handshake(ev_alt, ag_alt, 5U, sb) && sa[0] == sb[0] && sa[1] == sb[1]
    );
    HALO_CHECK(hj_protocol_handshake_fsm(ev1, ag1, 0U, sa) == 0 && sa[0] == 0U);
    HALO_CHECK(hj_protocol_handshake_fsm(NULL, ag1, 3U, sa) == -1);
    HALO_TEST_FINISH();
}
"""

HARD_JUMPTABLE_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="hj_bytecode_vm_exec",
        symbol_name="hj_bytecode_vm_exec",
        category="hard_jumptable_fsm",
        signature="int32_t hj_bytecode_vm_exec(const uint8_t *prog, size_t len, int32_t *regs_out)",
        reference_c=_HJ_VM_C,
        test_harness=_HJ_VM_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hj_tlv_frame_parser",
        symbol_name="hj_tlv_frame_parser",
        category="hard_jumptable_fsm",
        signature=(
            "uint32_t hj_tlv_frame_parser(const uint8_t *stream, size_t len, "
            "uint8_t *out_payload, size_t out_cap, uint32_t *out_info)"
        ),
        reference_c=_HJ_TLV_C,
        test_harness=_HJ_TLV_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hj_escape_lexer_fsm",
        symbol_name="hj_escape_lexer_fsm",
        category="hard_jumptable_fsm",
        signature=(
            "int32_t hj_escape_lexer_fsm(const uint8_t *src, size_t len, uint32_t *counts)"
        ),
        reference_c=_HJ_LEXER_C,
        test_harness=_HJ_LEXER_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hj_packet_router_action",
        symbol_name="hj_packet_router_action",
        category="hard_jumptable_fsm",
        signature=(
            "int32_t hj_packet_router_action(const uint8_t *cmds, size_t len, uint32_t *state)"
        ),
        reference_c=_HJ_ROUTER_C,
        test_harness=_HJ_ROUTER_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hj_rpn_opcode_stream",
        symbol_name="hj_rpn_opcode_stream",
        category="hard_jumptable_fsm",
        signature=(
            "int32_t hj_rpn_opcode_stream(const uint8_t *code, size_t len, int32_t *out_top)"
        ),
        reference_c=_HJ_RPN_C,
        test_harness=_HJ_RPN_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hj_protocol_handshake_fsm",
        symbol_name="hj_protocol_handshake_fsm",
        category="hard_jumptable_fsm",
        signature=(
            "int32_t hj_protocol_handshake_fsm(const uint8_t *ev_types, "
            "const uint8_t *ev_args, size_t count, uint32_t *session_out)"
        ),
        reference_c=_HJ_HANDSHAKE_C,
        test_harness=_HJ_HANDSHAKE_H,
        expected_tests=6,
    ),
)
