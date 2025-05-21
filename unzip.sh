#!/bin/bash
path=$1
cd $1
for file in `find . -name "*.zip"`
do
    folder=`basename $file .zip`
    mkdir "$folder"
    unzip "$file" -d "$folder"
done
