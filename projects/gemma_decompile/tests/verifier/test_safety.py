"""Unit tests for static safety checks on candidate C code."""

from __future__ import annotations

import pytest

from verifier.models import VerifierConfig
from verifier.safety import check_safety


@pytest.mark.parametrize(
    "bad_code",
    [
        "#include <stdio.h>\nint f(void) { return 0; }",
        "#include <unistd.h>\nint f(void) { return 0; }",
        "#include <windows.h>\nint f(void) { return 0; }",
        "#include MACRO_HDR\nint f(void) { return 0; }",
        '#include "../halo_harness.h"\nint f(void) { return 0; }',
        '#include "halo_harness.h"\nint f(void) { return 0; }',
        "#include <../stdlib.h>\nint f(void) { return 0; }",
        "#inc\\\nlude <stdio.h>\nint f(void) { return 0; }",
        "#pragma pack(1)\nint f(void) { return 0; }",
        '#embed "/etc/passwd"\nint f(void) { return 0; }',
        'int f(void) { __asm__("nop"); return 0; }',
        'int f(void) { asm("nop"); return 0; }',
        "__attribute__((constructor)) void init(void) {}",
        '#include <stdlib.h>\nint f(void) { return system("id"); }',
        "extern int system(const char *);\nint f(void) { return system(\"id\"); }",
        '#include <stdlib.h>\nconst char *f(void) { return getenv("HOME"); }',
        "#include <stdlib.h>\nvoid f(void) { exit(0); }",
        "#include <stdlib.h>\nvoid f(void) { _Exit(0); }",
        "#include <stdlib.h>\nvoid f(void) { abort(); }",
        "#include <stdlib.h>\nint f(void) { return atexit((void (*)(void))0); }",
        'int f(void) { printf("hi"); return 0; }',
        'void *f(void) { return fopen("/etc/passwd", "r"); }',
        "void f(void) { exit(0); }",
        '#include <stdlib.h>\nvoid *f(void) { return (void *)exit; }',
        'int f(void) { return open("/etc/passwd", 0); }',
        "extern int open(const char *, int);\nint f(void) { return 0; }",
        "int f(void) { return (int)(long)signal(2, 0); }",
        'int f(void) { return remove("a"); }',
        "int main(void) { return 0; }",
        "int f(void) { /* unclosed",
    ],
)
def test_safety_rejects_dangerous_constructs(bad_code: str) -> None:
    cfg = VerifierConfig()
    violations = check_safety(bad_code, cfg, has_shared_header=False)
    assert violations, f"Expected safety violation for:\n{bad_code}"


def test_safety_allows_common_word_locals_and_exit_labels() -> None:
    cfg = VerifierConfig()
    benign_code = (
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "int match_state(const char *buf, size_t len) {\n"
        "    char open = '(';\n"
        "    bool accept = true;\n"
        "    int signal = 0;\n"
        "    size_t remove = 0, rename = 0, bind = 1, connect = 2;\n"
        "    size_t listen = 3, clone = 4, kill = 5, raise = 6;\n"
        "    if (len == 0) {\n"
        "        goto exit;\n"
        "    }\n"
        "    if (buf[0] == open && accept) {\n"
        "        size_t sum_a = remove + rename + bind + connect;\n"
        "        signal = (int)(sum_a + listen + clone + kill + raise);\n"
        "    }\n"
        "exit:\n"
        "    return signal;\n"
        "}\n"
    )
    assert check_safety(benign_code, cfg, has_shared_header=False) == []


def test_safety_allows_safe_stdlib_usage() -> None:
    cfg = VerifierConfig()
    safe_stdlib = (
        "#include <stdlib.h>\n"
        "#include <stdint.h>\n"
        "int32_t safe_abs_diff(int32_t a, int32_t b, const int32_t *ptr) {\n"
        "    if (ptr == NULL) {\n"
        "        return abs(a - b);\n"
        "    }\n"
        "    size_t idx = 0U;\n"
        "    return abs(ptr[idx] - a);\n"
        "}\n"
    )
    assert check_safety(safe_stdlib, cfg, has_shared_header=False) == []


def test_safety_allows_clean_code_and_commented_banned_words() -> None:
    cfg = VerifierConfig()
    clean_code = (
        "#include <stdint.h>\n"
        "#include <stdbool.h>\n"
        "// Avoids system(), fopen(), printf(), asm, and #include <stdlib.h>.\n"
        "/* Does not call main() or exit(). */\n"
        "uint32_t safe_add(uint32_t a, uint32_t b) {\n"
        '    const char *label = "system printf stdlib.h";\n'
        "    (void)label;\n"
        "    return a + b;\n"
        "}\n"
    )
    assert check_safety(clean_code, cfg, has_shared_header=False) == []


def test_safety_allows_task_types_only_when_shared_header_enabled() -> None:
    cfg = VerifierConfig()
    code = '#include "task_types.h"\nint f(const Vec2 *v) { return v->x; }\n'
    assert check_safety(code, cfg, has_shared_header=False) != []
    assert check_safety(code, cfg, has_shared_header=True) == []
