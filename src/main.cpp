#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <unistd.h>

int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    const fs::path bin = fs::canonical("/proc/self/exe").parent_path();
    std::string script = (bin.parent_path() / "lib/plasma/app.py").string();
    std::vector<char *> args{const_cast<char *>("python3"), script.data()};
    args.insert(args.end(), argv + 1, argv + argc);
    args.push_back(nullptr);
    execvp(args[0], args.data());
    perror("PLASMA requires python3 for its control plane");
    return 1;
}
