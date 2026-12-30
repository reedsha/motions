; Windows NSIS installer hooks for motions-lab.
;
; Stops running bundled sidecars (motions-workbench.exe, ffmpeg.exe, ffprobe.exe)
; before installing or uninstalling so upgrades never hit
; "Error opening file for writing" or leave locked binaries behind.
; User data lives separately in %APPDATA%\org.motions.lab and is never touched here.

!define /ifndef MOTIONS_RM_ERROR_MORE_DATA 234

!macro MOTIONS_STOP_SIDECARS
  Push $0
  Push $1
  Push $2
  Push $3
  Push $R0
  Push $R1

  !insertmacro RestartManager_StartSession $R0
  ${If} $R0 != ""
    StrCpy $R1 "0"

    ${If} ${FileExists} "$INSTDIR\motions-workbench.exe"
      !insertmacro RestartManager_RegisterFile $R0 "$INSTDIR\motions-workbench.exe"
      StrCpy $R1 "1"
    ${EndIf}
    ${If} ${FileExists} "$INSTDIR\ffmpeg.exe"
      !insertmacro RestartManager_RegisterFile $R0 "$INSTDIR\ffmpeg.exe"
      StrCpy $R1 "1"
    ${EndIf}
    ${If} ${FileExists} "$INSTDIR\ffprobe.exe"
      !insertmacro RestartManager_RegisterFile $R0 "$INSTDIR\ffprobe.exe"
      StrCpy $R1 "1"
    ${EndIf}

    ${If} $R1 == "1"
      System::Call 'RSTRTMGR::RmGetList(i $R0, *i .r1, *i .r2, p 0, *i .r3) i .r0'
      ${If} $0 = ${MOTIONS_RM_ERROR_MORE_DATA}
        DetailPrint "Stopping running motions-lab background processes..."
        System::Call 'RSTRTMGR::RmShutdown(i $R0, i ${RmForceShutdown}, p 0) i .r0'
        ${If} $0 <> 0
          nsExec::Exec '"$SYSDIR\taskkill.exe" /F /T /IM motions-workbench.exe'
          Pop $0
        ${EndIf}
        Sleep 400
      ${EndIf}
    ${EndIf}

    !insertmacro RestartManager_EndSession $R0
  ${Else}
    ${If} ${FileExists} "$INSTDIR\motions-workbench.exe"
      nsExec::Exec '"$SYSDIR\taskkill.exe" /F /T /IM motions-workbench.exe'
      Pop $0
      Sleep 400
    ${EndIf}
  ${EndIf}

  Pop $R1
  Pop $R0
  Pop $3
  Pop $2
  Pop $1
  Pop $0
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro MOTIONS_STOP_SIDECARS
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro MOTIONS_STOP_SIDECARS
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $UpdateMode <> 1
    SetShellVarContext current
    Delete "$APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\motions-lab.vbs"
    Delete "$APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\motions-workbench.vbs"
    !insertmacro SetContext
  ${EndIf}
!macroend
