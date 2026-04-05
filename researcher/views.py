from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .ai_engine import ingest_document, run_ai_crew, get_relevant_context

def home(request):
    result = ""
    message = ""

    if request.method == "POST":
        # --- LOGIC FOR BUTTON 1: UPLOAD ---
        if 'upload_btn' in request.POST:
            uploaded_file = request.FILES.get('document')
            if uploaded_file:
                # Save file to Linux folder
                fs = FileSystemStorage()
                filename = fs.save(uploaded_file.name, uploaded_file)
                file_path = fs.path(filename)
                
                # Use our AI Engine to "Learn" the document
                message = ingest_document(file_path)
            else:
                message = "Please select a file first!"

        # --- LOGIC FOR BUTTON 2: RUN CREW ---
        elif 'ask_btn' in request.POST:
            user_query = request.POST.get('question')
            if user_query:
                # 1. Get only the relevant parts from the PDF (RAG)
                context_chunks = get_relevant_context(user_query)
                
                # 2. Send those parts to our CrewAI Agents
                result = run_ai_crew(user_query, context_chunks)
            else:
                message = "Please enter a question!"

    return render(request, 'index.html', {'result': result, 'message': message})