#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <sys/prctl.h>
#include <unistd.h>

// Bound the lifetime of the backend to the process holding its memory reservation.
int main(int argc,char **argv) {
    if (argc<3) return 2;
    const auto parent=std::strtol(argv[1],nullptr,10);
    if (prctl(PR_SET_PDEATHSIG,SIGKILL)<0 || getppid()!=parent) return 1;
    execvp(argv[2],argv+2);
    std::perror("exec backend");
    return 1;
}
