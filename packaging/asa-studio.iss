; Inno Setup 6 script for EEGC (embedded Python + WebView2 check).
;
; Build the stage first:
;   py packaging\build_windows.py --clean --download-python --install-deps --smoke
; then either open this file in the Inno Setup IDE or run:
;   ISCC.exe /DStageDir=<abs stage> /DOutputDir=<abs dist> packaging\asa-studio.iss
;
; The installer is per-user (no admin prompt).  It installs the embedded
; Python one-dir package and checks the Microsoft Edge WebView2 runtime after
; installation.  User data (data root + %USERPROFILE%\.config\asa-studio-v2)
; is never touched by install/uninstall.

#ifndef AppName
  #define AppName "EEGC"
#endif
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef StageDir
  #define StageDir "..\dist\ASAStudio"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{7B2D9E54-6C2B-4C6E-9A57-2D8B2C6E9F14}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=EEGC
DefaultDirName={localappdata}\Programs\EEGC
; AppendDefaultDirName=yes (Inno default) hides the folder dialog's
; "Make New Folder" button, so the install-path browse lacks it.
AppendDefaultDirName=no
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename=EEGC-{#AppVersion}-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
CloseApplications=no
RestartApplications=no
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\asa-studio.ico
VersionInfoVersion={#AppVersion}
VersionInfoDescription=EEGC installer (embedded Python + WebView2 check)
SetupIconFile=assets\asa-studio.ico

[Languages]
Name: "chinesesimp"; MessagesFile: "{#SourcePath}\languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,*.pyo,.pytest_cache"
; App icon (EEG snippet) used by shortcuts and the uninstall entry.
Source: "assets\asa-studio.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-B ""{app}\app\launcher.py"""; WorkingDir: "{app}\app"; IconFilename: "{app}\asa-studio.ico"; Comment: "EEGC desktop (needs WebView2)"
Name: "{group}\{#AppName} (HTTP fallback)"; Filename: "{app}\asa-studio.cmd"; Parameters: "--serve"; WorkingDir: "{app}"; IconFilename: "{app}\asa-studio.ico"; Comment: "Use this if WebView2 is unavailable"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-B ""{app}\app\launcher.py"""; WorkingDir: "{app}\app"; IconFilename: "{app}\asa-studio.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\python.exe"; Parameters: "-B ""{app}\app\launcher.py"" --smoke"; Flags: runhidden waituntilterminated; StatusMsg: "Checking the packaged runtime..."
Filename: "{app}\runtime\pythonw.exe"; Parameters: "-B ""{app}\app\launcher.py"""; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  WebView2Client = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  WebView2Url = 'https://developer.microsoft.com/microsoft-edge/webview2/';

function RegVersion(RootKey: Integer; const SubKey: String): String;
var
  Value: String;
begin
  Result := '';
  if RegQueryStringValue(RootKey, SubKey, 'pv', Value) then
    if (Value <> '') and (Value <> '0.0.0.0') and (Value <> '0.0.0') then
      Result := Value;
end;

function WebView2Version(): String;
var
  V: String;
begin
  V := RegVersion(HKLM64, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + WebView2Client);
  if V = '' then
    V := RegVersion(HKLM32, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + WebView2Client);
  if V = '' then
    V := RegVersion(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\' + WebView2Client);
  Result := V;
end;

procedure CheckWebView2();
var
  ErrorCode: Integer;
begin
  if WebView2Version() = '' then
  begin
    if MsgBox('Microsoft Edge WebView2 运行时未检测到。' + #13#10#13#10 +
              'EEGC 的桌面窗口需要 WebView2（Windows 10/11 通常已自带；' +
              '也可在安装 Edge 浏览器后获得）。' + #13#10#13#10 +
              '现在打开下载页面？安装后请重新启动 EEGC。' + #13#10 +
              '也可以从开始菜单使用 “EEGC (HTTP fallback)” 走本地浏览器界面。',
              mbConfirmation, MB_YESNO) = IDYES then
      ShellExec('open', WebView2Url, '', '', SW_SHOWNORMAL, ewNoWait, ErrorCode);
  end;
end;

var
  DataDirPage: TInputDirWizardPage;

function JsonStringField(const Json, Key: String): String;
var
  P, Q: Integer;
  V: String;
begin
  Result := '';
  P := Pos('"' + Key + '"', Json);
  if P = 0 then
    Exit;
  P := P + Length(Key) + 2;
  while (P <= Length(Json)) and (Json[P] <> ':') do
    Inc(P);
  if P > Length(Json) then
    Exit;
  Inc(P);
  while (P <= Length(Json)) and
        ((Json[P] = ' ') or (Json[P] = #9) or (Json[P] = #13) or (Json[P] = #10)) do
    Inc(P);
  if (P > Length(Json)) or (Json[P] <> '"') then
    Exit;
  Inc(P);
  Q := P;
  while (Q <= Length(Json)) do
  begin
    if (Json[Q] = '"') and (Json[Q - 1] <> '\') then
      Break;
    Inc(Q);
  end;
  V := Copy(Json, P, Q - P);
  StringChangeEx(V, '\\', '\', True);
  Result := V;
end;

function UserProfileDir(): String;
begin
  // Inno has no user-profile constant; fall back to the parent of Documents.
  Result := GetEnv('USERPROFILE');
  if Result = '' then
    Result := ExpandConstant('{userdocs}\..');
end;

function ConfigFilePath(): String;
begin
  Result := UserProfileDir() + '\.config\asa-studio-v2\config.json';
end;

function DefaultDataRoot(): String;
var
  V, Raw: String;
  Lines: TArrayOfString;
  I: Integer;
begin
  { Silent/automated installs can pass /DATA_ROOT="D:\path". }
  V := ExpandConstant('{param:DATA_ROOT|}');
  if V <> '' then
  begin
    Result := V;
    Exit;
  end;
  if RegQueryStringValue(HKCU, 'Software\ASA Studio', 'DataRoot', V) and (V <> '') then
  begin
    Result := V;
    Exit;
  end;
  if FileExists(ConfigFilePath()) then
  begin
    Raw := '';
    if LoadStringsFromFile(ConfigFilePath(), Lines) then
    begin
      for I := 0 to GetArrayLength(Lines) - 1 do
        Raw := Raw + Lines[I] + #10;
      V := JsonStringField(Raw, 'data_root');
      if V <> '' then
      begin
        Result := V;
        Exit;
      end;
    end;
  end;
  Result := UserProfileDir() + '\ASAStudio';
end;

procedure InitializeWizard();
begin
  // The 6th argument is the suggested name for "Make New Folder"; passing an
  // empty string hides that button in Inno's browse dialog.
  DataDirPage := CreateInputDirPage(wpSelectDir,
    '数据目录', '选择 EEGC 的数据根目录',
    '资产、运行记录和知识包都会保存在这里。之后仍可在应用的“设置”中修改。',
    False, SetupMessage(msgNewFolderName));
  DataDirPage.Add('数据根目录：');
  DataDirPage.Values[0] := DefaultDataRoot();
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Root: String;
begin
  Result := True;
  if (DataDirPage <> nil) and (CurPageID = DataDirPage.ID) then
  begin
    Root := Trim(DataDirPage.Values[0]);
    if Root = '' then
    begin
      MsgBox('请选择数据目录。', mbError, MB_OK);
      Result := False;
      Exit;
    end;
    if FileExists(Root) then
    begin
      MsgBox('该路径是一个文件，请选择目录。', mbError, MB_OK);
      Result := False;
    end;
  end;
end;

procedure ApplyDataRoot();
var
  Root, PythonExe, Helper: String;
  ResultCode: Integer;
begin
  if DataDirPage = nil then
    Exit;
  Root := Trim(DataDirPage.Values[0]);
  if Root = '' then
    Exit;
  Root := RemoveBackslashUnlessRoot(Root);
  PythonExe := ExpandConstant('{app}\runtime\python.exe');
  Helper := ExpandConstant('{app}\app\asa\ui\install_config.py');
  if (not FileExists(PythonExe)) or (not FileExists(Helper)) then
    Exit;
  if Exec(PythonExe, '-B "' + Helper + '" --data-root "' + Root + '"',
          '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0) then
    RegWriteStringValue(HKCU, 'Software\ASA Studio', 'DataRoot', Root);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    ApplyDataRoot();
    CheckWebView2();
  end;
end;

{ ------------------------------------------------------------------ }
{ Optional user-data removal at uninstall time (W6).                  }
{                                                                     }
{ Program files are always removed by Inno; the user config directory  }
{ (~/.config/asa-studio-v2, contains the DPAPI-encrypted API key) and  }
{ the configured data root are kept unless the user explicitly asks.   }
{                                                                      }
{ Prompt: shown in interactive uninstall, default = keep data.         }
{ Silent: only purges with /DELETEUSERDATA (never deletes silently by   }
{ default). The actual paths are resolved by the shipped helper so we   }
{ match the application's own config/data-root resolution.             }
{ ------------------------------------------------------------------ }
function CmdLineFlag(const Flag: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), Flag) = 0 then
    begin
      Result := True;
      Exit;
    end;
end;

function ReadInfoValue(const FileName, Key: String): String;
var
  Lines: TArrayOfString;
  I, P: Integer;
begin
  Result := '';
  if not LoadStringsFromFile(FileName, Lines) then
    Exit;
  for I := 0 to GetArrayLength(Lines) - 1 do
  begin
    P := Pos('=', Lines[I]);
    if (P > 0) and (Copy(Lines[I], 1, P - 1) = Key) then
    begin
      Result := Copy(Lines[I], P + 1, Length(Lines[I]) - P);
      Exit;
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  PythonExe, Helper, InfoFile, ConfigDir, DataRoot: String;
  ResultCode: Integer;
  DoPurge: Boolean;
  Summary: String;
begin
  if CurUninstallStep <> usUninstall then
    Exit;

  PythonExe := ExpandConstant('{app}\runtime\python.exe');
  Helper := ExpandConstant('{app}\app\asa\ui\uninstall_data.py');
  if (not FileExists(PythonExe)) or (not FileExists(Helper)) then
    Exit;

  InfoFile := ExpandConstant('{tmp}\asa-uninstall-info.txt');
  DeleteFile(InfoFile);
  Exec(PythonExe,
       '-B "' + Helper + '" --info "' + InfoFile + '"',
       ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, ResultCode);
  ConfigDir := ReadInfoValue(InfoFile, 'config_dir');
  DataRoot := ReadInfoValue(InfoFile, 'data_root');
  if (ConfigDir = '') and (DataRoot = '') then
    Exit;

  DoPurge := False;
  if UninstallSilent then
  begin
    { Silent mode: opt-in only; never destroy user data by default. }
    DoPurge := CmdLineFlag('/DELETEUSERDATA');
  end
  else
  begin
    Summary := '是否同时删除 EEGC 的用户数据？' + #13#10 + #13#10;
    if ConfigDir <> '' then
      Summary := Summary + '用户配置（含加密的 API Key）：' + #13#10 +
                 '  ' + ConfigDir + #13#10;
    if DataRoot <> '' then
      Summary := Summary + '数据根（资产/运行记录/知识包）：' + #13#10 +
                 '  ' + DataRoot + #13#10;
    Summary := Summary + #13#10 +
               '选择“是”将永久删除上述目录；选择“否”保留数据（默认，可稍后手动删除）。';
    DoPurge := MsgBox(Summary, mbConfirmation,
                      MB_YESNO or MB_DEFBUTTON2) = IDYES;
  end;

  if DoPurge then
    Exec(PythonExe,
         '-B "' + Helper + '" --purge "' + ConfigDir + '" "' + DataRoot + '"',
         ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;
