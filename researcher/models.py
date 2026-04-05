from django.db import models

class UploadedDocument(models.Model):
    # Change 'upload_url' to 'upload_to'
    file = models.FileField(upload_to='documents/') 
    uploaded_at = models.DateTimeField(auto_now_add=True)