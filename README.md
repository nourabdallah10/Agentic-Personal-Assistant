# Agentic Personal Assistant

A full-stack agentic RAG (Retrieval-Augmented Generation) application that allows users to upload PDF documents and chat with them using an intelligent AI agent.

## 🚀 Features

- **PDF Document Ingestion**: Upload and process PDF files into a vector database
- **Agentic Chat**: Intelligent agent that decides when to search the knowledge base
- **Conversation Memory**: Maintains context across multiple questions
- **Modern UI**: ChatGPT-like interface with file upload capabilities
- **Observability**: Integrated with LangSmith for monitoring and tracing

## 🏗️ Architecture

### Backend (Python/Django)
- **Server**: Django API with CORS and multipart PDF uploads
- **Agent**: LangGraph `create_react_agent` with OpenAI GPT-4o and checkpoint memory
- **Vector Database**: Pinecone for document storage and similarity search
- **Embeddings**: Pinecone Inference `llama-text-embed-v2` (same model as before; vectors are upserted with a `text` metadata field)
- **Observability**: LangSmith for tracing and monitoring (via LangChain env vars)

### Frontend (React/Vite)
- **UI Framework**: React with Vite for fast development
- **Styling**: ChatGPT-inspired dark theme interface
- **File Upload**: Drag-and-drop PDF upload with progress feedback
- **Chat Interface**: Real-time messaging with typing indicators

## 📋 Prerequisites

- Python 3.11+ recommended (3.14+ may work; use a venv if your environment blocks some wheels)
- Node.js (v18 or higher) for the Vite client
- npm
- Pinecone account with index created
- OpenAI API key
- LangSmith account (optional, for observability)

## 🛠️ Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd agentic-personal-assistant
   ```

2. **Install dependencies**
   ```bash
   npm run install:all
   ```

3. **Environment Configuration**
   ```bash
   cp backend/.env.example backend/.env
   ```

   Edit `backend/.env` with your API keys:
   ```env
   # LLM
   OPENAI_API_KEY=your_openai_api_key
   
   # Vector DB (Pinecone)
   PINECONE_API_KEY=your_pinecone_api_key
   PINECONE_INDEX=your_pinecone_index_name
   
   # LangSmith tracing
   LANGSMITH_TRACING=true
   LANGSMITH_ENDPOINT=https://api.smith.langchain.com
   LANGSMITH_API_KEY=langsmith_key
   LANGSMITH_PROJECT="Project name"
   ```

4. **Apply Django migrations** (creates the local SQLite DB used by Django)
   ```bash
   cd backend
   python manage.py migrate --noinput
   cd ..
   ```

## 🚀 Running the Application

### Development Mode
```bash
npm run dev
```
This starts Django on port **3001** (same URLs as before: `/api/chat`, `/api/ingest`) and the Vite client on **5173**.

### Individual Services
```bash
# Backend only
npm run dev:server

# Client only  
npm run dev:client
```

### Production-style backend
```bash
cd backend
python manage.py migrate --noinput
python manage.py runserver 0.0.0.0:3001
```

## 📁 Project Structure

```
agentic-personal-assistant/
├── backend/               # Django API server
│   ├── manage.py
│   ├── requirements.txt
│   ├── config/            # Django settings + URLs
│   └── rag/               # API views + RAG services
│       ├── views.py
│       ├── agent_service.py
│       ├── ingest_service.py
│       ├── pinecone_knowledge.py
│       └── tools.py
├── client/                # Frontend React app
│   ├── src/
│   │   ├── App.jsx        # Main application component
│   │   ├── App.css        # ChatGPT-like styling
│   │   └── main.jsx       # React entry point
│   └── package.json       # Client dependencies
├── backend/.env.example   # Environment variables template
├── package.json           # Root package with scripts
└── README.md              # This file
```

## 🔄 How It Works

### Document Ingestion
1. User uploads PDF via frontend
2. Django receives the file and extracts text using `PyPDFLoader`
3. Text is split into chunks (1000 chars with 200 overlap)
4. Chunks are embedded with Pinecone Inference (`llama-text-embed-v2`, `input_type=passage`)
5. Vectors are upserted into Pinecone with `metadata.text` containing the chunk text

### Chat Flow
1. User sends a message
2. LangGraph agent receives the message (checkpointed per `sessionId`, defaulting to `default`)
3. Agent decides whether to call the knowledge-base tool
4. If needed, embeds the query (`input_type=query`) and runs Pinecone similarity search
5. Agent uses retrieved context to generate a response
6. Response is returned as JSON `{ "answer": "..." }` to the client

## 🔧 Key Components

### Agent (`backend/rag/agent_service.py`)
- LangGraph `create_react_agent` with OpenAI `gpt-4o`
- `MemorySaver` checkpointing keyed by `thread_id` (`sessionId`)

### Search Tool (`backend/rag/tools.py`)
- Pinecone query path implemented in `pinecone_knowledge.py`
- Top-10 retrieval, returning concatenated chunk text

### Ingestion Pipeline (`backend/rag/ingest_service.py`)
- PDF text extraction and chunking
- Batch embedding + upsert (96 texts per batch)

### Frontend (`client/src/App.jsx`)
- React state management for chat and upload
- File upload with progress feedback
- Real-time chat interface with auto-scroll

## 🐛 Troubleshooting

### Common Issues

1. **Connection Refused Error**
   - Ensure server is running on port 3001
   - Check for port conflicts: `lsof -i :3001`

2. **Environment Variables Missing**
   - Verify `backend/.env` exists
   - Check all required API keys are set

3. **Pinecone API Errors**
   - Verify Pinecone index exists
   - Check API key permissions
   - Ensure embedding model matches ingestion/retrieval

4. **Dependency Installation Errors**
   - Use `--legacy-peer-deps` flag for peer dependency conflicts
   - Clear node_modules and reinstall if needed

## 📚 Technologies Used

- **Backend**: Python, Django, `django-cors-headers`
- **Frontend**: React, Vite
- **AI/ML**: LangChain, LangGraph, OpenAI GPT-4o
- **Vector DB**: Pinecone (Python SDK + Inference embeddings)
- **Observability**: LangSmith
- **Development**: Concurrently, ESLint (client)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.
