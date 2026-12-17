@echo off
REM Start the bundled H2O JVM. Leave this window open, then run voteclf fit.
cd /d "%~dp0.."
if not exist "lib\h2o.jar" (
  echo lib\h2o.jar missing. Run: python scripts\fetch_h2o_jar.py
  exit /b 1
)
java -Xmx4g -jar lib\h2o.jar -port 54321 -nthreads 1
