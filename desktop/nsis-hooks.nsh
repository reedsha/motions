!macro NSIS_HOOK_POSTINSTALL
  IfFileExists "$INSTDIR\motions.exe" 0 +2
    nsExec::ExecToLog '"$INSTDIR\motions.exe" path install --auto'
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  IfFileExists "$INSTDIR\motions.exe" 0 +2
    nsExec::ExecToLog '"$INSTDIR\motions.exe" path uninstall'
!macroend
