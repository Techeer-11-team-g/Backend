import os
from google.cloud import vision
from PIL import Image
from openai import OpenAI
import io

client_openai = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

def get_fashion_vectors(image_path):
    """
    1. 구글 비전으로 옷 좌표 찾기
    2. 이미지 크롭(가위질)
    3. 각 크롭 이미지를 벡터로 변환
    """
    # --- [Step 1] 구글 비전 API로 객체 찾기 ---
    client_vision = vision.ImageAnnotatorClient()
    with io.open(image_path, 'rb') as image_file:
        content = image_file.read()
    image = vision.Image(content=content)
    
    # 이미지 내의 사물들 위치 파악
    objects = client_vision.object_localization(image=image).localized_object_annotations
    
    results = []
    pil_img = Image.open(image_path)
    width, height = pil_img.size

    for obj in objects:
        # 상의(Top), 하의(Pants), 신발(Footwear) 등 패션 아이템만 골라내기
        if obj.name in ['Top', 'Pants', 'Footwear', 'Outerwear', 'Dress','Clothing', 'Shirt','Skirt','Shorts']:
            # --- [Step 2] 좌표 계산 및 크롭 ---
            verts = obj.bounding_poly.normalized_vertices
            # 구글은 0~1 사이 비율로 주므로 실제 픽셀 좌표로 변환
            left = verts[0].x * width
            top = verts[0].y * height
            right = verts[2].x * width
            bottom = verts[2].y * height
            
            cropped_img = pil_img.crop((left, top, right, bottom))
            
            # --- [Step 3] 벡터화 (Embedding) ---
            # 주의: OpenAI의 일반 embedding API는 텍스트용입니다. 
            # 여기서는 '이미지 특징 설명'을 통해 벡터를 생성하거나, 
            # 추후 CLIP 같은 전용 이미지 임베딩 API로 연결할 수 있습니다.
            
            # (임시) 테스트용으로 '아이템 종류'를 벡터화하는 코드
            response = client_openai.embeddings.create(
                input=f"A photo of a {obj.name}",
                model="text-embedding-3-small",
                dimensions=512
            )
            vector = response.data[0].embedding
            
            results.append({
                'category': obj.name,
                'vector': vector,
                'box': [left, top, right, bottom]
            })
            
    return results