# Windows x64 build

Basalt-Ada builds for an NVIDIA Ada GPU such as the RTX 4070. Install an NVIDIA R580 or newer driver, Visual Studio 2022 Build Tools 17.14 or newer with **Desktop development with C++**, CUDA Toolkit 13 or newer with Visual Studio integration, CMake 3.30 or newer, and Ninja.

Install Ninja with WinGet if it is not already available:

```powershell
winget install --id Ninja-build.Ninja -e
```

Open a plain Command Prompt. Find the Visual Studio installation with the x64 tools and initialize its compiler environment. Run the following commands directly at the prompt.

```cmd
for /f "usebackq delims=" %i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%i\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64
where cl
where link
```

Both compiler paths should contain `Hostx64\x64`. If the Start-menu **Developer PowerShell for VS 2022** opens an x86 environment, use the `VsDevCmd.bat` command above from a plain Command Prompt instead.

From the repository folder, configure for Ada (`sm_89`) and build all models. Use a separate directory to avoid reusing a Visual Studio generator cache in `build`.

```cmd
cmake -S . -B build-ninja -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build-ninja
```

Ninja uses `CUDA_PATH` or `PATH` to find `nvcc.exe`; do not pass a Visual Studio `-T cuda=...` toolset option with the Ninja generator. Check the finished executable from the repository folder with:

```cmd
bin\basalt.exe doctor
```

The engine loads cuBLAS 13 at runtime. If `doctor` reports a missing cuBLAS DLL, install the CUDA 13 cuBLAS package or put its `cublas64_13.dll` and `cublasLt64_13.dll` beside `bin\basalt.exe`.
