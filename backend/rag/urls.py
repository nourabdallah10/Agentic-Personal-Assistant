from django.urls import path

from rag import views

urlpatterns = [
    path("api/chat", views.chat),
    path("api/ingest", views.ingest),
]
