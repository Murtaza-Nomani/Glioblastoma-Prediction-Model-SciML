release=https://huggingface.co/datasets/LZimmer/PREDICT-GBM/resolve/a590fa11daed9b2b32a196db38ed8f982b3263e1
mkdir -p data/release data/adc_pet



curl -fL --retry 3 -C - -o data/release/predict_gbm.tar.gz "$release/predict_gbm.tar.gz" &&
  tar -xzf data/release/predict_gbm.tar.gz -C data



curl -fL --retry 3 -C - -o data/release/predict_gbm_adc_pet.tar.gz "$release/predict_gbm_adc_pet.tar.gz" &&
  tar -xzf data/release/predict_gbm_adc_pet.tar.gz -C data/adc_pet --strip-components=4