# Alternative reproduction: wheel built by build.sh (in ./wheels) installed over the stock image.
FROM vllm/vllm-openai-rocm:qwen4
COPY wheels/vllm-*.whl /tmp/
RUN pip install --no-deps --force-reinstall /tmp/vllm-*.whl && rm /tmp/vllm-*.whl
