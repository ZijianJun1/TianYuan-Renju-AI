#define UNICODE
#define _UNICODE
#include <windows.h>
#include <string>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR lpCmdLine, int nCmdShow) {
    wchar_t exePath[MAX_PATH * 4]{};
    DWORD len = GetModuleFileNameW(nullptr, exePath, MAX_PATH * 4);
    if (len == 0) return 1;

    std::wstring dir(exePath, len);
    size_t pos = dir.find_last_of(L"\\/");
    if (pos != std::wstring::npos) dir = dir.substr(0, pos);

    std::wstring targetDir = dir + L"\\app_opal";
    std::wstring targetExe = targetDir + L"\\天元国际连珠AI.exe";

    std::wstring cmd = L"\"" + targetExe + L"\"";
    if (lpCmdLine && lpCmdLine[0] != L'\0') {
        cmd += L" ";
        cmd += lpCmdLine;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = static_cast<WORD>(nCmdShow);
    PROCESS_INFORMATION pi{};

    if (!CreateProcessW(
            targetExe.c_str(),
            cmd.data(),
            nullptr,
            nullptr,
            FALSE,
            0,
            nullptr,
            targetDir.c_str(),
            &si,
            &pi)) {
        MessageBoxW(
            nullptr,
            L"未能找到 app_opal\\天元国际连珠AI.exe，请确保目录文件完整。",
            L"天元 · 国际连珠 AI (Opal 2.0)",
            MB_OK | MB_ICONERROR
        );
        return 1;
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
