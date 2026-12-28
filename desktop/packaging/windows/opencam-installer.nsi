; OpenCAM Studio Windows NSIS Installer Script (Apache-2.0)
; Build: makensis /DAPP_VERSION=0.8.3 /DDIST_DIR=..\..\dist\OpenCAM-Studio-win64 opencam-installer.nsi
; Supports silent enterprise deployment: OpenCAM-Studio-Setup-0.8.3-win64.exe /S

!include "MUI2.nsh"
!include "FileFunc.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "0.8.3"
!endif

!ifndef DIST_DIR
  !define DIST_DIR "..\..\dist\OpenCAM-Studio-win64"
!endif

!define APP_NAME "OpenCAM Studio"
!define APP_PUBLISHER "OpenCAM Project"
!define APP_EXE "opencam-desktop.exe"
!define APP_REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenCAMStudio"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "OpenCAM-Studio-Setup-${APP_VERSION}-win64.exe"
InstallDir "$PROGRAMFILES64\OpenCAM Studio"
InstallDirRegKey HKLM "Software\OpenCAM Studio" "InstallDir"
RequestExecutionLevel admin
Unicode true
SetCompressor /SOLID lzma

!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\..\..\LICENSE"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Russian"
!insertmacro MUI_LANGUAGE "English"

Section "OpenCAM Studio" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  File /r "${DIST_DIR}\*.*"

  WriteRegStr HKLM "Software\OpenCAM Studio" "InstallDir" "$INSTDIR"
  WriteRegStr HKLM "${APP_REGKEY}" "DisplayName" "${APP_NAME} ${APP_VERSION}"
  WriteRegStr HKLM "${APP_REGKEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKLM "${APP_REGKEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKLM "${APP_REGKEY}" "UninstallString" "$INSTDIR\Uninstall.exe"
  WriteRegStr HKLM "${APP_REGKEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
  WriteRegDWORD HKLM "${APP_REGKEY}" "NoModify" 1
  WriteRegDWORD HKLM "${APP_REGKEY}" "NoRepair" 1

  ; File associations for CAD/CAM workflows
  WriteRegStr HKCR ".ocproj" "" "OpenCAM.Project"
  WriteRegStr HKCR "OpenCAM.Project" "" "OpenCAM Project"
  WriteRegStr HKCR "OpenCAM.Project\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'

  WriteRegStr HKCR ".nc\OpenWithProgids" "OpenCAM.GCode" ""
  WriteRegStr HKCR "OpenCAM.GCode" "" "CNC G-Code Program"
  WriteRegStr HKCR "OpenCAM.GCode\shell\open\command" "" '"$INSTDIR\${APP_EXE}" --verify "%1"'

  WriteRegStr HKCR ".step\OpenWithProgids" "OpenCAM.STEP" ""
  WriteRegStr HKCR ".stp\OpenWithProgids" "OpenCAM.STEP" ""
  WriteRegStr HKCR "OpenCAM.STEP" "" "STEP CAD Solid"
  WriteRegStr HKCR "OpenCAM.STEP\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'

  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Uninstall.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}"

  WriteUninstaller "$INSTDIR\Uninstall.exe"
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\${APP_NAME}.lnk"
  RMDir /r "$SMPROGRAMS\${APP_NAME}"
  RMDir /r "$INSTDIR"

  DeleteRegKey HKCR "OpenCAM.Project"
  DeleteRegKey HKCR "OpenCAM.GCode"
  DeleteRegKey HKCR "OpenCAM.STEP"
  DeleteRegKey HKLM "${APP_REGKEY}"
  DeleteRegKey HKLM "Software\OpenCAM Studio"
SectionEnd
