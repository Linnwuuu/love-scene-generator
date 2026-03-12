import replicate
import gradio as gr
from openai import OpenAI
from PIL import Image
import requests
from io import BytesIO

HF_TOKEN = "你的HF_TOKEN"
REPLICATE_TOKEN = "你的REPLICATE_TOKEN"

text_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)
rep_client = replicate.Client(api_token=REPLICATE_TOKEN)

def 產生圖片(對話內容, 角色外貌):
    try:
        回應 = text_client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct:cerebras",
            messages=[
                {"role": "user", "content": f"Based on this conversation, describe a romantic anime scene in English in 1-2 sentences. Location, time of day, atmosphere only. Conversation: {對話內容}"}
            ],
            max_tokens=80,
        )
        場景描述 = 回應.choices[0].message.content.strip()

        角色描述 = f", {角色外貌}" if 角色外貌 else ""
        提示詞 = (
            f"masterpiece, best quality, ultra-detailed, "
            f"anime style, illustration, 2D, "
            f"romantic scene, {場景描述}{角色描述}, "
            f"beautiful lighting, cinematic, soft colors, "
            f"studio ghibli style"
        )

        output = rep_client.run(
            "cjwbw/anything-v3-better-vae:09a5805203f4c12da649ec1923bb7729517ca25fcac790e640eaa9ed66573b65",
            input={"prompt": 提示詞, "width": 768, "height": 768},
        )

        圖片網址 = output[0]
        圖片 = Image.open(BytesIO(requests.get(圖片網址).content))
        return 圖片, 場景描述

    except replicate.exceptions.ReplicateError as e:
        if "payment" in str(e).lower() or "billing" in str(e).lower():
            return None, "⚠️ 免費額度已用完！請到 https://replicate.com/account/billing 儲值，或換一個 API Key。"
        return None, f"❌ 發生錯誤：{str(e)}"

app = gr.Interface(
    fn=產生圖片,
    inputs=[
        gr.Textbox(label="💬 貼上你們的對話", placeholder="例如：我們在便利商店門口，外面下雨，他幫我撐傘", lines=4),
        gr.Textbox(label="👤 角色外貌設定（可選填）", placeholder="例如：girl with long black hair, boy with short black hair glasses", lines=2),
    ],
    outputs=[
        gr.Image(label="🎨 生成的場景圖"),
        gr.Textbox(label="📝 AI 場景描述"),
    ],
    title="✨ 戀愛場景生成器",
    description="貼上你跟角色的對話，AI 自動幫你生成專屬的動漫場景圖 💕",
    theme=gr.themes.Soft(),
    flagging_mode="never",
)

app.launch(share=True)
