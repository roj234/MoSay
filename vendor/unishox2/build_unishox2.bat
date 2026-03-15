@echo off
pushd %~dp0
clang unishox2.c -o unishox2.dll -O3 -flto=full -nostdlib -lmsvcrt --shared -Wl,--no-insert-timestamp,-s -DUNISHOX_API_WITH_OUTPUT_LEN
move unishox2.dll ..\..\src
popd