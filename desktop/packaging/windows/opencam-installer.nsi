; OpenCAM Studio Windows NSIS Installer Script (Apache-2.0)
; Build: makensis /DAPP_VERSION=0.8.11 /DDIST_DIR=..\..\dist\OpenCAM-Studio-win64 /DOUT_FILE=OpenCAM-Studio-Setup-win64.exe opencam-installer.nsi
; Supports silent enterprise deployment: OpenCAM-Studio-Setup-win64.exe /S

!include "MUI2.nsh"
!include "FileFunc.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "0.8.11"
!endif

!ifndef DIST_DIR
  !define DIST_DIR "..\..\dist\OpenCAM-Studio-win64"
!endif

!ifndef OUT_FILE
  !define OUT_FILE "OpenCAM-Studio-Setup-win64.exe"
!endif

!define APP_NAME "OpenCAM Studio"
!define APP_PUBLISHER "OpenCAM Project"
!define APP_EXE "opencam-desktop.exe"
!define APP_SERVER_EXE "opencam-server\opencam-server.exe"
!define APP_REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenCAMStudio"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUT_FILE}"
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
  ; Bundle opencam-desktop.exe launcher and opencam-server sidecar directory
  File /r "${DIST_DIR}\*.*"

  WriteRegStr HKLM "Software\OpenCAM Studio" "InstallDir" "$INSTDIR"
  WriteRegStr HKLM "${APP_REGKEY}" "DisplayName" "${APP_NAME} ${APP_VERSION}"
  WriteRegStr HKLM "${APP_REGKEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKLM "${APP_REGKEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKLM "${APP_REGKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKLM "${APP_REGKEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegStr HKLM "${APP_REGKEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
  WriteRegDWORD HKLM "${APP_REGKEY}" "NoModify" 1
  WriteRegDWORD HKLM "${APP_REGKEY}" "NoRepair" 1

  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKLM "${APP_REGKEY}" "EstimatedSize" "$0"

  ; File associations for CAD/CAM workflows (.ocproj, .step, .stp, .iges, .igs, .nc, .mpf, .eia, .min, .h)
  WriteRegStr HKCR ".ocproj" "" "OpenCAM.Project"
  WriteRegStr HKCR "OpenCAM.Project" "" "OpenCAM Project"
  WriteRegStr HKCR "OpenCAM.Project\DefaultIcon" "" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCR "OpenCAM.Project\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'

  WriteRegStr HKCR ".step\OpenWithProgids" "OpenCAM.STEP" ""
  WriteRegStr HKCR ".stp\OpenWithProgids" "OpenCAM.STEP" ""
  WriteRegStr HKCR "OpenCAM.STEP" "" "STEP CAD Solid"
  WriteRegStr HKCR "OpenCAM.STEP\DefaultIcon" "" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCR "OpenCAM.STEP\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'

  WriteRegStr HKCR ".iges\OpenWithProgids" "OpenCAM.IGES" ""
  WriteRegStr HKCR ".igs\OpenWithProgids" "OpenCAM.IGES" ""
  WriteRegStr HKCR "OpenCAM.IGES" "" "IGES CAD Model"
  WriteRegStr HKCR "OpenCAM.IGES\DefaultIcon" "" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCR "OpenCAM.IGES\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'

  WriteRegStr HKCR ".nc\OpenWithProgids" "OpenCAM.GCode" ""
  WriteRegStr HKCR ".mpf\OpenWithProgids" "OpenCAM.GCode" ""
  WriteRegStr HKCR ".eia\OpenWithProgids" "OpenCAM.GCode" ""
  WriteRegStr HKCR ".min\OpenWithProgids" "OpenCAM.GCode" ""
  WriteRegStr HKCR ".h\OpenWithProgids" "OpenCAM.GCode" ""
  WriteRegStr HKCR "OpenCAM.GCode" "" "CNC G-Code Program"
  WriteRegStr HKCR "OpenCAM.GCode\DefaultIcon" "" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCR "OpenCAM.GCode\shell\open\command" "" '"$INSTDIR\${APP_EXE}" --verify "%1"'

  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Uninstall.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}"

  WriteUninstaller "$INSTDIR\Uninstall.exe"
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, i 0, i 0)'
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\${APP_NAME}.lnk"
  RMDir /r "$SMPROGRAMS\${APP_NAME}"
  RMDir /r "$INSTDIR"

  DeleteRegValue HKCR ".step\OpenWithProgids" "OpenCAM.STEP"
  DeleteRegValue HKCR ".stp\OpenWithProgids" "OpenCAM.STEP"
  DeleteRegValue HKCR ".iges\OpenWithProgids" "OpenCAM.IGES"
  DeleteRegValue HKCR ".igs\OpenWithProgids" "OpenCAM.IGES"
  DeleteRegValue HKCR ".nc\OpenWithProgids" "OpenCAM.GCode"
  DeleteRegValue HKCR ".mpf\OpenWithProgids" "OpenCAM.GCode"
  DeleteRegValue HKCR ".eia\OpenWithProgids" "OpenCAM.GCode"
  DeleteRegValue HKCR ".min\OpenWithProgids" "OpenCAM.GCode"
  DeleteRegValue HKCR ".h\OpenWithProgids" "OpenCAM.GCode"

  DeleteRegKey HKCR "OpenCAM.Project"
  DeleteRegKey HKCR "OpenCAM.GCode"
  DeleteRegKey HKCR "OpenCAM.STEP"
  DeleteRegKey HKCR "OpenCAM.IGES"
  DeleteRegKey HKLM "${APP_REGKEY}"
  DeleteRegKey HKLM "Software\OpenCAM Studio"
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, i 0, i 0)'
SectionEnd
