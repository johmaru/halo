"""Training seed category taxonomy, target weights, and ELF mechanical gates."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from scripts.offline_prep.compile_elf import CompiledElfArtifact

_XMM_REG_RE = re.compile(r"\bxmm\d+\b", re.IGNORECASE)
INDIRECT_JMP_RE = re.compile(r"\bjmp\s+(?:qword ptr|r[a-z0-9]+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class TrainCategorySpec:
    """Specification and synthesis prompt guidance for one training seed category."""

    name: str
    weight: float
    description: str
    prompt_guidance: str
    require_multi_func: bool = False
    require_xmm: bool = False
    motifs: tuple[str, ...] = ()


TRAIN_CATEGORIES: tuple[TrainCategorySpec, ...] = (
    TrainCategorySpec(
        name="train_struct_layout",
        weight=0.26,
        description=(
            "Packed/padded/nested C structs, misaligned fields, multi-field checksum updates, "
            "and exact byte-offset mutations targeting E4B Thinking-OFF struct_layout regressions."
        ),
        prompt_guidance=(
            "Define 1 or 2 local C structs inside the code block (never rely on shared_header) "
            "with mixed-width fields (uint8_t, uint16_t, uint32_t, uint64_t, small fixed arrays) "
            "creating realistic natural alignment padding. Read and update pointer-to-struct "
            "fields deterministically without UB or strict-aliasing violations."
        ),
        motifs=(
            "network packet header descriptor update",
            "nested telemetry record ring entry",
            "sparse block header with alignment padding and tags",
            "scheduler task control block state update",
            "fixed-slot memory slab descriptor bookkeeping",
            "disk extent table entry validation and merge",
            "sensor calibration block with byte flags and timestamps",
            "inode metadata block field packing and crc tag",
            "DMA descriptor chain node validation and offset shift",
            "audio frame header with channel bitmask and sequence",
            "cache line slot descriptor replacement policy update",
            "PCIe-like config register shadow struct normalization",
            "telemetry FIFO cursor descriptor advance and wrap",
            "B-tree page slot header compaction metadata",
            "ELF-style section descriptor bounds and flag validator",
            "ring buffer producer/consumer aligned slot descriptor",
            "nested bounding-box AABB transform with status flags",
            "sparse matrix CSR row-slice header normalization",
            "watchdog timer state block update with sequence mask",
            "cryptographic nonce/counter block descriptor update",
            "CAN-bus frame payload and arbitration header pack",
            "histogram bucket summary struct accumulation",
            "nvme submission queue command entry field pack",
            "usb transfer descriptor status and length update",
            "spi flash sector erase metadata struct reconciliation",
            "ethernet vlan frame descriptor tag rewrite",
            "ipv6 extension header cursor and hop limit struct",
            "tcp window scaling and seq/ack state record update",
            "quic short header connection-id descriptor slice",
            "gpu command buffer fence and stride header block",
            "page-table entry flags and physical frame descriptor",
            "buddy-allocator free-block header order coalesce",
            "journal transaction commit block header validation",
            "fat-style directory short-name attribute struct update",
            "wal log segment frame header sequence and crc pack",
            "lz4-style frame descriptor block-size flags decode",
            "wav riff chunk header sample-rate alignment update",
            "bmp/tga pixel format header stride normalization",
            "quaternion + int16 imu pose sample packet calibrate",
            "gps ephemeris subframe telemetry record normalize",
            "motor controller pid telemetry struct clamp update",
            "battery management cell-voltage pack alarm struct",
            "smart-card apdu command header struct validation",
            "mqtt fixed header remaining-length descriptor parse",
            "coap option delta and token descriptor struct pack",
            "ntp timestamp + stratum header precision normalize",
            "midi track event delta-time and channel struct",
            "raft log-entry metadata index and term reconcile",
        ),
    ),
    TrainCategorySpec(
        name="train_state_machine",
        weight=0.28,
        description=(
            "Dense multi-state switch/transition FSMs, protocol frame decoders, lexers, "
            "and small deterministic bytecode interpreters."
        ),
        prompt_guidance=(
            "Implement a deterministic finite-state machine, protocol parser, or compact VM "
            "with 4 to 7 distinct states (using clean switch/case tables or if/else-if chains) "
            "processing an input byte/token stream and updating an output buffer or state struct. "
            "Moderate dense switch tables are allowed when cleanly structured, but avoid "
            "sprawling 10+ case switches with unreachable blocks. Ensure clean signedness and "
            "zero -Wall -Wextra warnings."
        ),
        motifs=(
            "SLIP/COBS framing decoder state machine",
            "varint + tag wire protocol parser",
            "bracketed command tokenizer FSM",
            "compact stack arithmetic bytecode step evaluator",
            "ANSI-like escape sequence classifier FSM",
            "RLE decompression state machine with bounds checks",
            "hex-escape string unescaper state machine",
            "CSV/TSV quoted-field token scanner FSM",
            "HDLC bit-stuffing / byte-stuffing decoder FSM",
            "UTF-8 multi-byte codepoint validator state machine",
            "line-comment & block-comment C lexer state machine",
            "DNS-label length-prefixed name validator FSM",
            "INI key=value section parser state machine",
            "traffic-signal intersection controller transition FSM",
            "elevator/lift dispatch state transition evaluator",
            "vending/coin-accumulator change dispenser FSM",
            "register-based mini VM instruction step",
            "TCP-like simplified connection handshake state table",
            "delta-encoded integer stream decoder FSM",
            "expression parenthesis & operator precedence validator FSM",
            "UART parity & start/stop frame assembler FSM",
            "JSON-subset number & string literal scanner FSM",
            "AT-command modem response parser FSM",
            "NMEA GPS sentence checksum & field tokenizer FSM",
            "Morse code dot/dash symbol stream decoder FSM",
            "PPM/PBMA ASCII image header token parser FSM",
            "chunked transfer-encoding hex-length stream FSM",
            "MIDI running-status byte stream parser FSM",
            "Modbus RTU frame address/function/crc stepper FSM",
            "CAN-FD frame delimiter & DLC length validator FSM",
            "XMODEM packet block/seq/complement validator FSM",
            "BASE64 padded 4-char state decoder FSM",
            "Base32 lowercase/uppercase chunk validator FSM",
            "URL percent-encoding normalizer & error FSM",
            "HTTP header line CR/LF whitespace folder FSM",
            "SMTP 3-digit reply code multiline parser FSM",
            "RESP Redis array/bulk-string header parser FSM",
            "PPP LCP packet type & magic-number validator FSM",
            "binary TLV length-prefixed record stream walker FSM",
            "zigzag signed protobuf field skip/read FSM",
            "UTF-16 surrogate pair sequence validator FSM",
            "regex character-class escape range validator FSM",
            "glob wildcard matcher iterative state stepper",
            "C integer literal hex/octal/binary lexer FSM",
            "floating-point mantissa/exponent syntax scanner FSM",
            "two-wire I2C controller ACK/NACK bus phase FSM",
            "battery charger precharge/cc/cv/done transition FSM",
            "watchdog heartbeat window & fault-latch recovery FSM",
        ),
    ),
    TrainCategorySpec(
        name="train_multi_func_tu",
        weight=0.16,
        description=(
            "Entry function calling 1-2 static noinline helper functions in the same TU "
            "to train clean reconstruction of non-inlined FUN_* helpers."
        ),
        prompt_guidance=(
            "Define 1 recursive `static` helper function (e.g. divide-and-conquer range fold, "
            "recursive array partition/merge, recursive expression evaluator, or recursive "
            "prefix-block helper) called by the non-recursive entry function, NEVER using "
            "`__attribute__`. Recursion ensures clang -O3 keeps the static helper as a separate "
            "non-inlined `FUN_*` sub-function."
        ),
        require_multi_func=True,
        motifs=(
            "divide-and-conquer range maximum subarray sum (recursive helper)",
            "recursive array quicksort-style Lomuto k-th order helper",
            "recursive bottom-up/top-down Fenwick-style prefix accumulator",
            "recursive binary-splitting weighted dot-product fold",
            "recursive bitwise trie / MSB radix partition count",
            "recursive Fibonacci/linear-recurrence matrix exponentiation step",
            "recursive heapify sift-down helper on bounded uint32 array",
            "recursive integer power / modular exponentiation with combine",
            "recursive balanced bracket depth scorer over byte slice",
            "recursive quadtree / 1D segment-tree range GCD fold",
            "recursive pair-sum inversion/crossings count over i16 slice",
            "recursive RPN/prefix token tree evaluator over int32 opcodes",
            "recursive flood/span run-length coalescing helper",
            "recursive Gray-code order permutation fold",
            "recursive CRC/FNV Merkle pairwise hash tree reducer",
            "recursive midpoint ternary peak/valley search helper",
            "recursive subset-XOR Gaussian basis insertion helper",
            "recursive Chebyshev-style recurrence evaluator",
            "recursive bounding-interval split/merge count helper",
            "recursive run-median pivot selection helper",
            "recursive integer Karatsuba-style limb-split multiply fold",
            "recursive prefix-XOR balanced split counter",
            "recursive bitonic merge step over fixed uint16 slice",
            "recursive ternary trie longest-match prefix scorer",
            "recursive Strassen-inspired 2x2 block matrix accumulate",
            "recursive extended-GCD Bezout coefficient helper",
            "recursive integer square-root Newton bisection helper",
            "recursive binary-tree array heap validation helper",
            "recursive Cantor pairing decode/encode range fold",
            "recursive Huffman-style weight pair combine helper",
            "recursive Morton 2D box overlap subdivision counter",
            "recursive polynomial Horner split evaluation helper",
            "recursive Hamming-distance midpoint split minimum",
            "recursive skyline interval max-height merge helper",
            "recursive monotonic stack span divide-and-conquer fold",
            "recursive bit-reversal FFT permutation butterfly step",
        ),
    ),
    TrainCategorySpec(
        name="train_simd_vectorized",
        weight=0.12,
        description=(
            "Countable flat loops over contiguous int16_t/uint16_t/int32_t/uint32_t buffers "
            "that auto-vectorize into SSE2 xmm instructions under clang -O3."
        ),
        prompt_guidance=(
            "Operate over contiguous non-aliasing input/output pointers (`const T * restrict` or "
            "clean independent arrays) with fixed trip counts >= 16 or countable `size_t n` loops "
            "using simple integer arithmetic (saturating add/clamp, XOR masks, dot products, "
            "elementwise min/max) so clang -O3 emits SSE2 xmm instructions."
        ),
        require_xmm=True,
        motifs=(
            "clamped int16 audio sample bias and gain",
            "uint8 threshold mask + pop-accumulate filter",
            "uint32 pairwise XOR and affine mix over aligned arrays",
            "int32 bounded dot product and difference norm",
            "int16 stereo channel interleave/mix loop",
            "uint16 clamped histogram bucket increment",
            "uint8 RGBA-style 4-byte channel invert and alpha clamp",
            "int32 axpy linear vector scale-and-add loop",
            "uint32 vector Hamming/XOR mismatch accumulator loop",
            "int16 FIR 3-tap sliding average filter over array",
            "uint16 Saturating add + bit-rotate array transform",
            "int32 vector absolute-difference SAD accumulator",
            "uint8 byte-range lowercase-to-uppercase ASCII vector map",
            "uint32 elementwise min/max array zip into dst buffer",
            "int16 DC offset removal and scale vector pass",
            "uint16 weighted sum reduction of two contiguous arrays",
            "int32 prefix-independent poly evaluate over u32 vector",
            "uint8 Nibble-swap + XOR mask vector transform",
            "int32 squared L2 norm accumulation without overflow",
            "uint32 conditional select blend between two arrays",
            "int16 hard-clip peak limiter vector loop",
            "uint8 grayscale luma threshold binary mask output",
            "int32 pairwise vector average round-up into dst",
            "uint16 byte-swap endianness lane convert loop",
            "uint32 mask-and-shift bitfield extract across vector",
            "int16 two-channel mid/side stereo transform pass",
            "uint8 additive saturate noise-gate zeroing vector loop",
            "int32 elementwise Manhattan distance reduction loop",
            "uint16 quantized bucket clamp-and-pack vector map",
            "uint32 rotated parity checksum vector accumulator",
            "int16 linear fade-in ramp multiply-shift pass",
            "uint8 two-source bitwise majority vote array filter",
        ),
    ),
    TrainCategorySpec(
        name="train_array_pointer",
        weight=0.08,
        description=(
            "Pointer-heavy indexing, two-pointer scans, bounds guards, binary search, "
            "and aliasing-safe in-place array transforms."
        ),
        prompt_guidance=(
            "Use explicit pointer traversal, two-pointer partitioning, sliding windows, or "
            "in-place swaps with defensive NULL / length==0 / aliasing edge-case handling."
        ),
        motifs=(
            "in-place Dutch national flag three-way partition",
            "monotonic queue / two-pointer bounded subarray span",
            "sorted array deduplication returning new length",
            "lower/upper bound interval merge over uint32 ranges",
            "cyclic array block rotation via three reversals",
            "UTF-8-like prefix validation & byte span scan",
            "sorted two-array unique intersection count",
            "in-place zero-compaction preserving relative order",
            "binary search insertion index with duplicate upper bound",
            "sliding-window distinct-byte substring length finder",
            "two-pointer pair-sum closest to target in sorted slice",
            "in-place odd/even parity stable-or-partition rearrange",
            "run-length encoding in-place write-if-fits compressor",
            "longest flat plateau length in sorted int32 array",
            "circular ring-buffer copy-out with wraparound pointers",
            "longest common prefix scan across offset pointer pairs",
            "two-pointer palindrome byte verification skipping masks",
            "bounded substring byte pattern find via naive window",
            "adjacent element delta-encode & undo prefix validation",
            "majority element Boyer-Moore vote + verification scan",
            "sorted two-array symmetric difference merge count",
            "in-place signed negative-before-positive split partition",
            "fixed-window moving minimum over bounded int32 array",
            "sparse byte-run trim leading and trailing sentinel span",
            "in-place reverse subranges separated by zero sentinel",
            "two-pointer sorted container most-water area max",
        ),
    ),
    TrainCategorySpec(
        name="train_core_zero_warn",
        weight=0.10,
        description=(
            "Bit-manipulation, checksum/PRNG, signed/unsigned arithmetic, and careful shift/width "
            "patterns enforcing zero clang -Wall -Wextra warnings."
        ),
        prompt_guidance=(
            "Focus on bitfields, mask-and-shift packing, saturating signed integer ops cleanly, "
            "modular arithmetic, and branchless clamping using explicit `<stdint.h>` "
            "types so clang -O2 -Wall -Wextra produces 0 warnings."
        ),
        motifs=(
            "Morton 2D Z-order encode/decode bit interleaving",
            "xorshift/splitmix state advance + range projection",
            "IEEE/Castagnoli tableless CRC variant with custom poly",
            "saturating i32/i64 arithmetic with overflow-free rounding",
            "bitboard trailing-zero scan + population parity mix",
            "fixed-point Q16.16 multiply-accumulate clamping",
            "IEEE-754 float32 software sign/exp/mantissa bit pack",
            "Base32/Base64 6-bit packed nibble encoder over u32 words",
            "zigzag signed-to-unsigned Varint32 codec helpers",
            "count leading zeros + integer log2 floor/ceil helper",
            "constant-time signed min/max and branchless select",
            "Fletcher-32 / Adler-32 modular checksum accumulation",
            "Murmur3-style fmix32/fmix64 avalanche finalizer",
            "bit-reversal 32-bit/64-bit word SWAR permutation",
            "byte-endian swap + unaligned little-endian u64 read",
            "Hamming(7,4) or SECDED syndrome parity encode/repair",
            "overflow-safe signed i64 average and midpoint clamp",
            "unsigned Montgomery or Barrett 32-bit modular multiply",
            "sparse bitset popcount + kth-set-bit rank scan",
            "branchless Gray code to binary and binary to Gray mix",
            "Hilbert 2D curve index-to-(x,y) bit rotation transform",
            "Pearson/FNV-1a 64-bit unaligned byte-block digest",
            "branchless BCD decimal pack/unpack 32-bit nibble step",
            "saturating uint16 Q8.8 exponential moving step",
            "constant-time signed abs diff + clamp helper",
            "Lehmer/PCG32 LCG permutation step with rotation",
            "IEEE-754 float16-to-int32 software round-to-nearest",
            "Feistel 4-round balanced 64-bit integer permutation",
            "CRC-16-CCITT bit-by-bit polynomial remainder helper",
            "branchless signed division round-to-nearest-even helper",
        ),
    ),
)

CATEGORY_BY_NAME: dict[str, TrainCategorySpec] = {c.name: c for c in TRAIN_CATEGORIES}


def allocate_category_counts(total_functions: int) -> dict[str, int]:
    """Deterministically allocate ``total_functions`` across categories by target weight."""
    if total_functions < 1:
        raise ValueError(f"total_functions must be >= 1, got {total_functions}")
    raw = [(spec.name, spec.weight * total_functions) for spec in TRAIN_CATEGORIES]
    counts = {name: math.floor(val) for name, val in raw}
    remainder = total_functions - sum(counts.values())
    order = sorted(raw, key=lambda item: (item[1] - math.floor(item[1]), item[1]), reverse=True)
    for name, _ in order[:remainder]:
        counts[name] += 1
    return counts


def check_category_elf_gate(category: str, artifact: CompiledElfArtifact) -> list[str]:
    """Verify category-specific compiled ELF invariants (multi-func symbols, SSE2 xmm)."""
    spec = CATEGORY_BY_NAME.get(category)
    if spec is None:
        return []
    failures: list[str] = []
    if spec.require_multi_func and len(artifact.extra_func_addrs) < 1:
        failures.append(
            f"category '{category}' requires >= 1 non-inlined helper symbol, "
            "got 0 extra_func_addrs"
        )
    if spec.require_xmm and not _XMM_REG_RE.search(artifact.asm):
        failures.append(
            f"category '{category}' requires SSE2 xmm instructions at -O3, none found in asm"
        )
    return failures
