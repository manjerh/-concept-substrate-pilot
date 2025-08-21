.PHONY: prepare run clean

prepare:
	python src/prepare_data.py

run:
	python src/run_baselines.py

clean:
	rm -rf data/*.jsonl results/*.json results/*.md
