#!/usr/bin/env bash
# Reassemble and decompress the >100 MiB dataset files from dataset/ into their exact original paths.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

for gz in \
  dataset/hai-21.03/train1.csv.gz \
  dataset/hai-21.03/train2.csv.gz \
  dataset/hai-21.03/train3.csv.gz \
  dataset/MachineLearningCSV/MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv.gz \
  dataset/MachineLearningCSV/MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv.gz \
  dataset/MachineLearningCSV/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv.gz
do
  out="${gz%.gz}"
  if [ -f "$gz" ] && [ ! -f "$out" ]; then
    echo "Decompressing $gz -> $out"
    gzip -dk "$gz"
  fi
done

if [ -f dataset/PJM.xlsx.part00 ] && [ ! -f dataset/PJM.xlsx ]; then
  echo "Joining dataset/PJM.xlsx.part* -> dataset/PJM.xlsx"
  cat dataset/PJM.xlsx.part* > dataset/PJM.xlsx
fi

if [ -f dataset/MachineLearningCSV.zip.part00 ] && [ ! -f dataset/MachineLearningCSV.zip ]; then
  echo "Joining dataset/MachineLearningCSV.zip.part* -> dataset/MachineLearningCSV.zip"
  cat dataset/MachineLearningCSV.zip.part* > dataset/MachineLearningCSV.zip
fi

echo "All large dataset files restored."
