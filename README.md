# Podcast Summarizer 

End-to-end ML pipeline for podcast summarizer with evaluation and monitoring.

## Stack
- **Ingestion**: Listen Notes API + OpenAI Whisper (local transcription)
- **Summarization**: Claude claude-sonnet-4-6 via map reduce chunking
- **Evaluation**: ROUGE, BERTScore, LLM-as-Judge (5 dimensions)
- **Monitoring**: SQLite + Welch t-test drift detection
- **API**: FastAPI with rate limiting and request logging
- **CI/CD**: GitHub Actions (CI gate, deploy, nightly eval gate)
- **Infra**: Docker multi-stage build, docker-compose

## Quickstart
```bash 
cp .env.example .env #add your API keys
make pipeline #ingest -> preprocess -> summarize -> eval -> monitor
make api #start FastAPI on :8000
```