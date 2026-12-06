# DocuForge-AR web dashboard, ready for Hugging Face Spaces (Docker SDK) or any Docker host.
#
#   docker build -t docuforge-ar .
#   docker run -p 7860:7860 docuforge-ar                 # then open the link printed in the logs
#
# Port: $PORT (default 7860, the Spaces default). Access token: set DOCUFORGE_TOKEN (a Space secret)
# for a fixed one; otherwise a random token is generated at each start and printed in the logs.
# faster-whisper is left out (smaller, faster build): the engine then uses TTS word boundaries.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000: the app folder (projects/, .env, generated sounds) is its own.
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/app/projects /home/user/app/assets/generated /home/user/app/examples \
    && chown -R user:user /home/user/app
WORKDIR /home/user/app

COPY requirements.txt ./
RUN grep -viE '^[[:space:]]*faster-whisper' requirements.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY --chown=user docuforge ./docuforge
COPY --chown=user assets/fonts ./assets/fonts
COPY --chown=user assets/music ./assets/music
COPY --chown=user assets/sfx ./assets/sfx
COPY --chown=user assets/ambience ./assets/ambience
COPY --chown=user assets/AUDIO_CREDITS.md ./assets/
COPY --chown=user examples/demo_script.json ./examples/

USER user
ENV HOME=/home/user

EXPOSE 7860

CMD ["sh", "-c", "exec python -m docuforge web --host 0.0.0.0 --port \"${PORT:-7860}\" ${DOCUFORGE_TOKEN:+--token \"$DOCUFORGE_TOKEN\"}"]
