# C++ exercises (M1-15 to M1-17)

## Build and run

From the repository root, with the virtual environment active:

```powershell
python -m ziglang c++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -o cpp/hello.exe cpp/hello.cpp
.\cpp\hello.exe
```

Swap `hello` for `pointers` or `containers`. `g++` with the same flags works too: all
three files build without warnings on zig 0.17.1 (clang 22) and on MinGW g++ 6.3.0.

Leave out `-O1`/`-O2` here. Optimized `zig c++` builds define `NDEBUG`, which removes every
`assert`, and the asserts are what check the claims in these files.

**Compile versus run.** The compile command turns source into machine code and reports type
errors and warnings; nothing in `main` executes. Running starts the resulting `.exe`, which no
longer needs the compiler or the source. `hello.cpp` shows the split: its version text was
fixed at compile time.

Your `C:\MinGW` g++ targets 32-bit. That is fine for these exercises, but 64-bit Python cannot
load a 32-bit DLL, so the inference engine is built with zig instead.

## What each name refers to (`pointers.cpp`)

```text
 stack (main)                          heap
 ┌───────────────────────┐
 │ int n        = 99     │◄─── r   (another name for n; cannot be re-aimed)
 │ int other    = 99     │◄──┐
 │ int* p ───────────────┼───┘     (holds an address; can be re-aimed or null)
 │ unique_ptr outer ─────┼────────► Tracer "heap"   freed when outer is reset or destroyed
 │ vector v {ptr,size,cap}┼───────► [1][2][3]       moves when v outgrows its capacity
 └───────────────────────┘
```

| Parameter | Copies? | Can change the caller's object? | Can be null? |
|---|---|---|---|
| `int x` | yes | no | no |
| `int* x` | the address only | yes | yes |
| `int& x` | no | yes | no |
| `const std::string& s` | no | no | no |

**Dangling references.** `dangling()` in `pointers.cpp` returns a reference to a local that is
destroyed on return. clang reports it as `-Wreturn-stack-address`. The compiler does not catch
the second case, section 5: a reference into a `vector` dangles once the vector reallocates.

## Why RAII prevents resource bugs (`containers.cpp`)

The destructor runs on every way out of a scope: falling off the end, `return`, or an exception.
`work()` shows it: the slot count is back to 0 after a normal return and after a throw, with no
cleanup code at either exit. `std::vector`, `std::string` and `std::unique_ptr` do the same for
heap memory.

A growing `vector` allocates a larger block and moves everything across. Capacity doubles here,
so 1000 `push_back`s cost 11 reallocations and each append is O(1) on average. `reserve(1000)`
removes all 11.
