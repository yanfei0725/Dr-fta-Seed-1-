// Native Win32 mini debugger (v2): first-chance exception capture + full PDB symbolization
// + raw stack scan robust to omitted frame pointers + all-thread context dump + ODS capture.
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <algorithm>

#pragma comment(lib, "dbghelp.lib")

struct ModInfo {
    DWORD64 base = 0;
    DWORD size = 0;
    std::string path;
};

static std::vector<ModInfo> g_mods;
static std::vector<ModInfo> g_pendingMods;
static std::map<DWORD, HANDLE> g_threads;
static HANDLE g_mainProc = nullptr;
static bool g_symReady = false;

static DWORD get_image_size(HANDLE hProc, DWORD64 base) {
    IMAGE_DOS_HEADER dos = {};
    SIZE_T rd = 0;
    if (!ReadProcessMemory(hProc, (LPCVOID)base, &dos, sizeof(dos), &rd)) return 0;
    if (dos.e_magic != IMAGE_DOS_SIGNATURE) return 0;
    IMAGE_NT_HEADERS64 nt = {};
    if (!ReadProcessMemory(hProc, (LPCVOID)(base + dos.e_lfanew), &nt, sizeof(nt), &rd)) return 0;
    if (nt.Signature != IMAGE_NT_SIGNATURE) return 0;
    return nt.OptionalHeader.SizeOfImage;
}

static void add_module(DWORD64 base, const std::string& path) {
    DWORD sz = get_image_size(g_mainProc, base);
    g_pendingMods.push_back({base, sz, path});
    if (g_symReady) {
        DWORD64 loaded = SymLoadModuleEx(g_mainProc, nullptr, path.c_str(), nullptr, base, sz, nullptr, 0);
        ModInfo m{base, sz, path};
        g_mods.push_back(m);
    }
}

static std::string addr_info(DWORD64 addr) {
    char tmp[1024];
    for (auto& m : g_mods) {
        if (addr >= m.base && addr < m.base + m.size) {
            std::string modName = m.path.substr(m.path.find_last_of("\\/") + 1);
            char symBuf[sizeof(SYMBOL_INFO) + 1024] = {};
            PSYMBOL_INFO sym = (PSYMBOL_INFO)symBuf;
            sym->SizeOfStruct = sizeof(SYMBOL_INFO);
            sym->MaxNameLen = 1023;
            DWORD64 disp = 0;
            IMAGEHLP_LINE64 line = {};
            line.SizeOfStruct = sizeof(line);
            DWORD lDisp = 0;
            snprintf(tmp, sizeof(tmp), "%s+0x%llx", modName.c_str(), (unsigned long long)(addr - m.base));
            std::string s = tmp;
            if (g_symReady && SymFromAddr(g_mainProc, addr, &disp, sym)) {
                snprintf(tmp, sizeof(tmp), "  [%s+0x%llx]", sym->Name, (unsigned long long)disp);
                s += tmp;
            }
            if (g_symReady && SymGetLineFromAddr64(g_mainProc, addr, &lDisp, &line)) {
                snprintf(tmp, sizeof(tmp), "  (%s:%lu)", line.FileName, (unsigned long)line.LineNumber);
                s += tmp;
            }
            return s;
        }
    }
    return "";
}

static void dump_thread_full(HANDLE hThread, bool isMain, int maxFrames) {
    CONTEXT ctx = {};
    ctx.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(hThread, &ctx)) {
        printf("[DBG] GetThreadContext err=%lu\n", GetLastError());
        return;
    }
    printf("  RIP=%s\n", addr_info(ctx.Rip).c_str());
    printf("  RAX=0x%llx RBX=0x%llx RCX=0x%llx RDX=0x%llx RSI=0x%llx RDI=0x%llx RSP=0x%llx RBP=0x%llx\n",
           ctx.Rax, ctx.Rbx, ctx.Rcx, ctx.Rdx, ctx.Rsi, ctx.Rdi, ctx.Rsp, ctx.Rbp);
    fflush(stdout);

    STACKFRAME64 sf = {};
    sf.AddrPC.Offset = ctx.Rip; sf.AddrPC.Mode = AddrModeFlat;
    sf.AddrFrame.Offset = ctx.Rbp; sf.AddrFrame.Mode = AddrModeFlat;
    sf.AddrStack.Offset = ctx.Rsp; sf.AddrStack.Mode = AddrModeFlat;
    CONTEXT wctx = ctx;
    for (int i = 0; i < maxFrames; ++i) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, g_mainProc, hThread, &sf, &wctx,
                         nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr)) break;
        if (sf.AddrPC.Offset == 0) break;
        printf("  [SW %02d] %s\n", i, addr_info(sf.AddrPC.Offset).c_str());
    }
    fflush(stdout);

    // Raw stack scan for return addresses into loaded code modules (robust to RBP omission)
    const int kWords = 256;
    DWORD64 buf[kWords] = {};
    SIZE_T rd = 0;
    if (ReadProcessMemory(g_mainProc, (LPCVOID)ctx.Rsp, buf, sizeof(buf), &rd)) {
        printf("  [RAW-STACK] RSP+... candidates:\n");
        int printed = 0;
        for (int i = 0; i < kWords && printed < 30; ++i) {
            std::string s = addr_info(buf[i]);
            if (!s.empty() && s.find("unknown") == std::string::npos) {
                printf("    RSP+0x%03x: %s\n", i * 8, s.c_str());
                printed++;
            }
        }
        fflush(stdout);
    }
}

static void dump_all_threads(DWORD crashTid) {
    DWORD pid = 0;
    for (auto& kv : g_threads) { (void)kv; }
    // Get pid from toolhelp
    HANDLE snapP = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapP != INVALID_HANDLE_VALUE) {
        PROCESSENTRY32 pe = {}; pe.dwSize = sizeof(pe);
        if (Process32First(snapP, &pe)) {
            do {
                if (pe.th32ProcessID != 0) {
                    // find our main process pid via thread list below
                }
            } while (Process32Next(snapP, &pe));
        }
        CloseHandle(snapP);
    }
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te = {}; te.dwSize = sizeof(te);
    // find pid from existing thread handle map (g_threads keys -> check owner via OpenThread not trivial; store g_pid)
    extern DWORD g_pidVal;
    (void)pid;
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID == g_pidVal) {
                if (te.th32ThreadID == crashTid) continue; // already dumped
                HANDLE hT = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
                if (hT) {
                    SuspendThread(hT);
                    // make sure thread belongs to our process (we already checked owner pid)
                    printf("=== OTHER THREAD tid=%lu ===\n", (unsigned long)te.th32ThreadID);
                    CONTEXT ctx = {}; ctx.ContextFlags = CONTEXT_CONTROL;
                    if (GetThreadContext(hT, &ctx)) {
                        printf("  RIP=%s\n", addr_info(ctx.Rip).c_str());
                        DWORD64 buf[64] = {}; SIZE_T rd = 0;
                        if (ReadProcessMemory(g_mainProc, (LPCVOID)ctx.Rsp, buf, sizeof(buf), &rd)) {
                            int printed = 0;
                            for (int i = 0; i < 64 && printed < 10; ++i) {
                                std::string s = addr_info(buf[i]);
                                if (!s.empty()) { printf("    RSP+0x%02x: %s\n", i * 8, s.c_str()); printed++; }
                            }
                        }
                    }
                    ResumeThread(hT);
                    CloseHandle(hT);
                    fflush(stdout);
                }
            }
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
}
DWORD g_pidVal = 0;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: mini_dbg.exe <exe> [args...]\n"); return 2; }
    std::string cmdLine;
    for (int i = 1; i < argc; ++i) { if (i > 1) cmdLine += " "; cmdLine += "\"" + std::string(argv[i]) + "\""; }
    std::vector<char> cmdBuf(cmdLine.begin(), cmdLine.end());
    cmdBuf.push_back('\0');

    STARTUPINFOA si = {}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessA(argv[1], cmdBuf.data(), nullptr, nullptr, TRUE,
                        DEBUG_ONLY_THIS_PROCESS, nullptr, nullptr, &si, &pi)) {
        fprintf(stderr, "CreateProcess failed err=%lu\n", GetLastError());
        return 3;
    }
    g_mainProc = pi.hProcess;
    g_pidVal = pi.dwProcessId;
    g_threads[pi.dwThreadId] = pi.hThread;

    bool done = false;
    while (!done) {
        DEBUG_EVENT de = {};
        if (!WaitForDebugEvent(&de, INFINITE)) break;
        DWORD contStatus = DBG_CONTINUE;

        switch (de.dwDebugEventCode) {
        case CREATE_PROCESS_DEBUG_EVENT: {
            char path[MAX_PATH] = {0};
            if (de.u.CreateProcessInfo.lpImageName) {
                DWORD64 addr = 0; SIZE_T rd = 0;
                ReadProcessMemory(g_mainProc, de.u.CreateProcessInfo.lpImageName, &addr, sizeof(addr), &rd);
                if (addr) ReadProcessMemory(g_mainProc, (LPCVOID)addr, path, sizeof(path)-1, &rd);
            }
            if (!path[0]) strncpy_s(path, argv[1], MAX_PATH-1);
            add_module((DWORD64)de.u.CreateProcessInfo.lpBaseOfImage, path);
            if (de.u.CreateProcessInfo.hFile) CloseHandle(de.u.CreateProcessInfo.hFile);
            break;
        }
        case LOAD_DLL_DEBUG_EVENT: {
            char path[MAX_PATH] = {0};
            if (de.u.LoadDll.lpImageName) {
                DWORD64 addr = 0; SIZE_T rd = 0;
                ReadProcessMemory(g_mainProc, de.u.LoadDll.lpImageName, &addr, sizeof(addr), &rd);
                if (addr) ReadProcessMemory(g_mainProc, (LPCVOID)addr, path, sizeof(path)-1, &rd);
            }
            add_module((DWORD64)de.u.LoadDll.lpBaseOfDll, path[0] ? path : "");
            if (de.u.LoadDll.hFile) CloseHandle(de.u.LoadDll.hFile);
            break;
        }
        case CREATE_THREAD_DEBUG_EVENT: {
            HANDLE hT = OpenThread(THREAD_ALL_ACCESS, FALSE, de.dwThreadId);
            if (hT) g_threads[de.dwThreadId] = hT;
            break;
        }
        case EXIT_THREAD_DEBUG_EVENT:
            break;
        case EXIT_PROCESS_DEBUG_EVENT: {
            DWORD code = de.u.ExitProcess.dwExitCode;
            printf("[DBG] PROCESS EXIT code=0x%08lx (%d)\n", code, (int)code);
            fflush(stdout);
            done = true;
            break;
        }
        case OUTPUT_DEBUG_STRING_EVENT: {
            if (de.u.DebugString.nDebugStringLength > 0) {
                char buf[8192] = {0};
                DWORD toRead = de.u.DebugString.nDebugStringLength;
                if (toRead > 8191) toRead = 8191;
                SIZE_T rd = 0;
                if (ReadProcessMemory(g_mainProc, (LPCVOID)de.u.DebugString.lpDebugStringData, buf, toRead, &rd) && rd > 0) {
                    std::string msg(buf, strnlen(buf, rd));
                    if (msg.find("[Norm][alpc") == std::string::npos) { // skip host shell IPC noise
                        printf("[ODS] %s%s", msg.c_str(), (msg.back() == '\n') ? "" : "\n");
                        fflush(stdout);
                    }
                }
            }
            break;
        }
        case EXCEPTION_DEBUG_EVENT: {
            const EXCEPTION_RECORD& er = de.u.Exception.ExceptionRecord;
            DWORD code = er.ExceptionCode;
            int firstChance = de.u.Exception.dwFirstChance;
            if (!g_symReady) {
                SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_EXACT_SYMBOLS);
                if (SymInitialize(g_mainProc, nullptr, FALSE)) {
                    g_symReady = true;
                    for (auto& pm : g_pendingMods) {
                        if (pm.base == 0 || pm.path.empty()) continue;
                        DWORD64 h = SymLoadModuleEx(g_mainProc, nullptr, pm.path.c_str(), nullptr, pm.base, pm.size, nullptr, 0);
                        printf("[SYM] loaded %s base=0x%llx size=0x%x handle=0x%llx err=%lu\n",
                               pm.path.c_str(), (unsigned long long)pm.base, pm.size, (unsigned long long)h, GetLastError());
                    }
                    fflush(stdout);
                } else {
                    printf("[SYM] SymInitialize failed err=%lu\n", GetLastError());
                    fflush(stdout);
                }
                for (auto& m : g_pendingMods) g_mods.push_back(m);
                g_pendingMods.clear();
                contStatus = DBG_CONTINUE;
                break;
            }
            if (code == EXCEPTION_BREAKPOINT && firstChance) { contStatus = DBG_CONTINUE; break; }
            if (code == DBG_CONTROL_C || code == 0x40010006 || code == 0x406d1388) { contStatus = DBG_CONTINUE; break; }

            printf("\n[DBG] EXCEPTION code=0x%08lx flags=0x%lx first=%d tid=%lu addr=%s\n",
                   code, (unsigned long)er.ExceptionFlags, firstChance, (unsigned long)de.dwThreadId,
                   addr_info((DWORD64)(uintptr_t)er.ExceptionAddress).c_str());
            if (code == 0xc0000005 && er.NumberParameters >= 2) {
                printf("  AV access_type=%llu (0=read,1=write,8=exec) fault_data_addr=0x%llx\n",
                       (unsigned long long)er.ExceptionInformation[0], (unsigned long long)er.ExceptionInformation[1]);
            }
            if (er.NumberParameters >= 1) {
                printf("  AV/code params[0..%lu]:", (unsigned long)er.NumberParameters);
                for (ULONG i = 0; i < er.NumberParameters && i < 6; ++i) printf(" 0x%llx", (unsigned long long)er.ExceptionInformation[i]);
                printf("\n");
            }
            if (code == 0xe06d7363 && er.NumberParameters >= 2) {
                DWORD64 obj = (DWORD64)er.ExceptionInformation[1];
                BYTE raw[128] = {}; SIZE_T rd = 0;
                if (ReadProcessMemory(g_mainProc, (LPCVOID)obj, raw, sizeof(raw), &rd)) {
                    for (int off = 8; off <= 64; off += 8) {
                        DWORD64 pval = *(DWORD64*)(raw + off);
                        if (pval > 0x10000ULL && pval < 0x7fffffffffffULL) {
                            char sb[256] = {}; SIZE_T r2 = 0;
                            if (ReadProcessMemory(g_mainProc, (LPCVOID)pval, sb, sizeof(sb)-1, &r2) && r2 > 4) {
                                int good = 0; while (good < (int)r2 && sb[good] >= 32 && sb[good] < 127) good++;
                                if (good >= 5) { printf("  [CPP-EXC str ptr @obj+%d]: %.*s\n", off, good, sb); break; }
                            }
                        }
                        // inline SSO candidate
                        int good = 0; while (good < 16 && raw[off+good] >= 32 && raw[off+good] < 127) good++;
                        if (good >= 8) printf("  [CPP-EXC inline @obj+%d]: %.*s\n", off, good, (char*)(raw+off));
                    }
                }
            }
            fflush(stdout);

            HANDLE hT = g_threads.count(de.dwThreadId) ? g_threads[de.dwThreadId] : OpenThread(THREAD_ALL_ACCESS, FALSE, de.dwThreadId);
            printf("=== CRASHING THREAD tid=%lu ===\n", (unsigned long)de.dwThreadId);
            if (hT) dump_thread_full(hT, true, 40);
            fflush(stdout);
            dump_all_threads(de.dwThreadId);

            if (code == 0xc0000409 || code == 0xc0000374 || (code == 0xc0000005 && !firstChance)) {
                done = true;
                contStatus = DBG_EXCEPTION_NOT_HANDLED;
            } else if (!firstChance) {
                done = true;
                contStatus = DBG_EXCEPTION_NOT_HANDLED;
            } else {
                contStatus = DBG_EXCEPTION_NOT_HANDLED;
            }
            break;
        }
        default:
            break;
        }
        ContinueDebugEvent(de.dwProcessId, de.dwThreadId, contStatus);
        if (done) {
            TerminateProcess(g_mainProc, 0xC0000005u);
            break;
        }
    }
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return 0;
}
