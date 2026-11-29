#!/bin/bash
# Streams the user's scene (read-only) into a test instance that plays physics with the walker; prints timings.
# usage: bench_play.sh <port> <tag> [extra args]
port=$1; tag=$2; shift 2
cd /e/blender_rt/build
(timeout 300 ./blender_rt.exe --no-test-scene --wait-bridge --port $port --capture bench_$tag.bmp --capture-frames 600 \
   --phys-demo 3 --phys-play 60 --phys-script $SCRIPT --no-ui --uncapped "$@" > bench_$tag.log 2>&1 &)
sleep 2
BRT_PORT=$port BRT_HOLD_SECONDS=40 timeout 280 /e/bd/blender.exe -b "E:/BD8PROJECT/untitled.blend" --python ../tools/e2e_blendfile.py > /dev/null 2>&1
sleep 6
grep -aE "STATS|PHYS|PASSES" bench_$tag.log
