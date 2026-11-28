import pandas as pd 
import fastapi as FastApi
import uvicorn 
import torch
import torchvision 

app = FastApi()
app.get("/name")
def insert_name (name:str):
    return("Welcome to this space Mr." f"{name}")

if __name__ == "__main__":
    uvicorn.run(app, host = "127.0.01", port = 8000)