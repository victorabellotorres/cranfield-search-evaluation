#!/bin/bash

dir="cranfield/d"
total_words=0
count=0
max_words=0

# Loop over all the files
for file in "$dir"/*; do
    if [ -f "$file" ]; then
        # Count the words of the file using wc -w
        words=$(wc -w < "$file")
        
        total_words=$((total_words + words))

        if [ "$words" -gt "$max_words" ]; then
            max_words="$words"
        fi

        count=$((count + 1))
    fi
done

# Calculate and show the media
if [ "$count" -gt 0 ]; then
    # Using awk to get the average with 2 decimal places
    media=$(awk "BEGIN {printf \"%.2f\", $total_words / $count}")
    echo "Processed files: $count"
    echo "Total words: $total_words"
    echo "Max words: $max_words"
    echo "Average words per document: $media"
else
    echo "No documents found in folder $dir"
fi
