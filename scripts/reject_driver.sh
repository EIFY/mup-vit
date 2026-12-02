#!/bin/bash

scripts=("lr.sh" "lr_eff_transfer.sh" "done")
scripts=("${scripts[@]/#/reject_}")
len=${#scripts[@]}

python reject_script_gen.py

while [ ! -f reject_done ]; do
	for ((i=0; i<$len-1; i++)); do
		curr="${scripts[i]}"
		next="${scripts[i+1]}"
		if [ ! -f $next ]; then
			echo "$curr -> $next"
			bash $curr
			rm ${scripts[*]}
			python reject_script_gen.py
			break
		fi
	done
done
