import os.path
from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from langchain_google_community.gmail.loader import GMailLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore 
from langchain_core.documents import Document  
from googleapiclient.discovery import build
from langchain_core.documents import Document
load_dotenv()

def get_gmail_credentials():
    """Handles the Google OAuth flow and saves a token for future use."""
    SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
    creds = None
    
    # The file token.json stores the user's access and refresh tokens.
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
        
    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            # This looks for your credentials.json file downloaded from Google Cloud
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return creds

# def run_ingestion():
#     print("Step 1: Authenticating and loading Gmail...")
#     creds = get_gmail_credentials()
#     loader = GMailLoader(creds=creds, n=50) 
    
#     # This returns ChatSessions, which contain lists of messages
#     chat_sessions = loader.load() 
    
#     print(f"Step 2: Converting {len(chat_sessions)} email sessions to documents...")
#     docs = []
#     for session in chat_sessions:
#         # Extract content from each message in the session
#         for message in session["messages"]:
#             content = message.content
#             # Save relevant metadata like sender/subject if available
#             metadata = message.additional_kwargs 
#             docs.append(Document(page_content=content, metadata=metadata))
    
#     print(f"Splitting {len(docs)} documents into chunks...")
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
#     chunks = text_splitter.split_documents(docs)  # This will now work!
    
#     print("Step 3: Creating embeddings and saving to Qdrant...")
#     # WARNING: This step requires Docker to be running Qdrant at localhost:6333
#     embeddings = OpenAIEmbeddings()
    
#     QdrantVectorStore.from_documents(
#         chunks,
#         embeddings,
#         url="http://localhost:6333",
#         collection_name="personal_emails",
#         force_recreate=True 
#     )
    
#     print("✅ Success! Your emails are indexed in the Vector Database.")

#----------------------recent 50 from inbox-------------------

def run_ingestion():
    print("Step 1: Authenticating Gmail...")
    creds = get_gmail_credentials()
    
    # Use the raw Gmail API to bypass LangChain's "Chat" restriction
    service = build('gmail', 'v1', credentials=creds)
    
    # Query your INBOX for the last 500 emails
    print("Step 2: Fetching 500 emails from Inbox...")
    results = service.users().messages().list(userId='me', labelIds=['INBOX'], maxResults=500).execute()
    messages = results.get('messages', [])
    
    docs = []
    print(f"Downloading content for {len(messages)} emails...")
    for msg in messages:
        # Fetch the actual email payload
        txt = service.users().messages().get(userId='me', id=msg['id'], format='minimal').execute()
        snippet = txt.get('snippet', '')
        
        # Save it as a standard LangChain Document
        if snippet:
            docs.append(Document(page_content=snippet, metadata={"id": msg['id']}))
            
    # Step 3: Splitting
    print(f"Splitting {len(docs)} documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)
    
    # Step 4: Storage
    print("Step 3: Creating embeddings and saving to Qdrant...")
    embeddings = OpenAIEmbeddings()
    QdrantVectorStore.from_documents(
        chunks,
        embeddings,
        url="http://localhost:6333",
        collection_name="personal_emails",
        force_recreate=True 
    )
    print("✅ Success! Your true Inbox is now indexed in Qdrant.")

if __name__ == "__main__":
    run_ingestion()