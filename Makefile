include .env

.PHONY: features screening deidentify annotation scores e0 threshold

features:
	depression-features \
		--spreadsheet "$(INPUT_SPREADSHEET)" \
		--audio-root "$(AUDIO_ROOT)" \
		--output "$(FROZEN_DATAFRAME)" \
		--feature-root "$(FROZEN_FEATURE_ROOT)" \
		--transcription-root "$(FROZEN_TRANSCRIPTION_ROOT)" \
		--config "$(PIPELINE_CONFIG)"

screening:
	depression-cbt-screening \
		--input-root "$(FROZEN_TRANSCRIPTION_ROOT)" \
		--output-root "$(FROZEN_SCREENING_ROOT)" \
		--config "$(CBT_CONFIG)"

deidentify:
	depression-deidentify \
		--input-root "$(FROZEN_SCREENING_ROOT)" \
		--output-root "$(FROZEN_DEIDENTIFIED_ROOT)"

annotation:
	depression-annotation \
		--input-root "$(FROZEN_DEIDENTIFIED_ROOT)" \
		--spreadsheet "$(INPUT_SPREADSHEET)" \
		--output "$(ANNOTATION_BOOK)"

scores:
	depression-scores \
		--input-root "$(FROZEN_DEIDENTIFIED_ROOT)" \
		--reference-spreadsheet "$(INPUT_SPREADSHEET)" \
		--output "$(SCORES)" \
		--config "$(PIPELINE_CONFIG)"

e0:
	depression-e0 \
		--annotations "$(BASE1)" \
		--predictions "$(SCORES)" \
		--workbook "$(BOOK)"

e1:
	depression-e1 development\
		--annotations "$(BASE1)" \
		--predictions "$(SCORES)" \
		--workbook "$(BOOK)"
