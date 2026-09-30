#!/bin/bash
echo '=== all .pyc/.py files in lib mentioning Res2Net ==='
find ~/RJ/SAM-RNet-exp18-res448/lib -iname '*res2net*'

echo '=== NetWork_Res2Net50 module contents (best effort disassembly of class names) ==='
strings ~/RJ/SAM-RNet-exp18-res448/lib/models_Res2Net50.pyc 2>/dev/null | grep -i "^Network\|^class\|interFA\|Channel4" | head -20

echo '=== CamoFormer cfg requirements (look at __init__ body) ==='
sed -n '1,80p' ~/RJ/SAM-RNet-exp18-res448/lib/VIT/CamoFormer.py

echo '=== does any repo dir have a Train script already wired for CamoFormer or Res2Net? ==='
grep -rl "Res2Net\|CamoFormer" --include='run_train*.py' ~/RJ/SAM-RNet-*/ 2>/dev/null
echo DONE2
