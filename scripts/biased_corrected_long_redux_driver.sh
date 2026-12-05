#!/bin/bash

scripts=("c_sq_lr.sh" "bias.sh" "training_budgets.sh" "done")
scripts=("${scripts[@]/#/biased_corrected_long_redux_}")

len=${#scripts[@]}

python biased_corrected_long_redux_script_gen.py

while [ ! -f biased_corrected_long_redux_done ]; do
	for ((i=0; i<$len-1; i++)); do
		curr="${scripts[i]}"
		next="${scripts[i+1]}"
		if [ ! -f $next ]; then
			echo "$curr -> $next"
			bash $curr
			rm ${scripts[*]}
			python biased_corrected_long_redux_script_gen.py
			break
		fi
	done
done
