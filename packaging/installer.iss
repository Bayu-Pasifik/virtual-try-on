; Inno Setup 6 script for the CPU build (T3.2).
; Build the app first (packaging\build.bat), then: ISCC.exe packaging\installer.iss
; Output: D:\program\vto-build\installer\VirtualTryOn-Setup-<version>.exe
;
; Installs per user (no admin) because the app writes its data folder next to the .exe;
; Program Files would not be writable. The folder page is shown so it can go on drive D.

#define AppName "Virtual Try-On"
#define AppVersion "0.1.0"
#define BuildDir "D:\program\vto-build\dist\VirtualTryOn"

[Setup]
AppId={{6C1F3E7A-6A57-4E0B-9E7B-5D1E0F3B2A41}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Bayu-Pasifik
DefaultDirName={localappdata}\Programs\VirtualTryOn
DisableDirPage=no
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=D:\program\vto-build\installer
OutputBaseFilename=VirtualTryOn-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\VirtualTryOn.exe
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Buat shortcut di Desktop"; GroupDescription: "Shortcut:"; Flags: unchecked

[Files]
Source: "{#BuildDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\VirtualTryOn.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\VirtualTryOn.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VirtualTryOn.exe"; Description: "Jalankan {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Program files only. The data folder (wardrobe, screenshots, models) is kept unless removed by hand.
Type: filesandordirs; Name: "{app}\_internal"
