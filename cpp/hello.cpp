// M1-15: compile and run from a plain shell. See cpp/README.md for the commands.
#include <iostream>

int main() {
    // These macros are fixed when the program is compiled, not when it runs.
    std::cout << "Hello from C++ (standard " << __cplusplus << ", compiler " << __VERSION__
              << ", " << 8 * sizeof(void*) << "-bit)\n";
}
