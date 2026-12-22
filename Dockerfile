FROM tensorflow/serving:2.15.1

COPY ./serving_model_dir /models/credit-risk-model
COPY ./monitoring/prometheus.config /monitoring/prometheus.config

ENV MODEL_NAME=credit-risk-model
ENV MODEL_BASE_PATH=/models
ENV MONITORING_CONFIG=/monitoring/prometheus.config
ENV PORT=8501

EXPOSE 8501

RUN printf '#!/bin/bash\nset -e\nexec tensorflow_model_server \\\n  --port=8500 \\\n  --rest_api_port=${PORT:-8501} \\\n  --model_name=${MODEL_NAME} \\\n  --model_base_path=${MODEL_BASE_PATH}/${MODEL_NAME} \\\n  --monitoring_config_file=${MONITORING_CONFIG} \\\n  "$@"\n' > /usr/bin/tf_serving_entrypoint.sh \
    && chmod +x /usr/bin/tf_serving_entrypoint.sh

ENTRYPOINT ["/usr/bin/tf_serving_entrypoint.sh"]
