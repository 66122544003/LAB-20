#!/usr/bin/env python3
import rospy
from std_msgs.msg import String
import ollama
from langchain.prompts import PromptTemplate
import re  # สำหรับจับคำด้วย regex


class SenderNode:
    def __init__(self):
        rospy.init_node("sender_node", anonymous=True)
        self.pub = rospy.Publisher("/box", String, queue_size=10)
        rospy.loginfo("sender_node is ready to publish on /box")

    def send_message(self, sentiment):
        if sentiment:
            msg = String()
            msg.data = sentiment
            self.pub.publish(msg)
            rospy.loginfo(f"[INFO] Published: {sentiment}")


# Prompt Template สำหรับสั่ง AI ให้ตอบเฉพาะ green, red, neutral
prompt_template = PromptTemplate.from_template(
    """
    You are an AI sentiment classifier.

    Please analyze the sentiment of the given sentence and respond with exactly one word only:

    - "green" if the sentence is positive.
    - "red" if the sentence is negative.
    - "neutral" if the sentiment is unclear or neutral.

    Respond ONLY with one of these words. No explanations, no punctuation, no extra text.

    Examples:
    Input: "I love this!"
    Output: green

    Input: "This is terrible."
    Output: red

    Input: "It is on the table."
    Output: neutral

    Now, analyze this sentence:
    {input}
    """
)


# ดึงเฉพาะคำตอบ green, red หรือ neutral จากข้อความยาวของ AI
def model_response_generator(input_text):
    formatted_prompt = prompt_template.format(input=input_text)
    stream = ollama.chat(
        model="gemma3:4b",  # เปลี่ยนชื่อโมเดลได้ตามที่ติดตั้งในเครื่องคุณ
        messages=[{"role": "user", "content": formatted_prompt}],
        stream=True,
    )

    full_response = ""
    for chunk in stream:
        full_response += chunk["message"]["content"]

    # ค้นหาคำ green, red, หรือ neutral จากคำตอบ
    match = re.search(r"\b(green|red|neutral)\b", full_response.lower())
    if match:
        return match.group(1)
    else:
        return None  # ถ้าไม่มีคำที่ตรง ให้ return None


if __name__ == "__main__":
    sender = SenderNode()
    print("ยินดีต้อนรับสู่ระบบวิเคราะห์อารมณ์ AI!")
    print("พิมพ์ข้อความแล้วกด Enter เพื่อวิเคราะห์ หรือพิมพ์ 'exit' เพื่อออก\n")

    while not rospy.is_shutdown():
        user_input = input("คุณ: ").strip()
        if user_input.lower() == "exit":
            print("ขอบคุณที่ใช้บริการ!")
            break

        print("AI: กำลังวิเคราะห์อารมณ์...")
        sentiment = model_response_generator(user_input)

        if not sentiment:
            print("AI: คำตอบไม่ชัดเจน โปรดลองใหม่อีกครั้ง.")
            rospy.logwarn("AI response does not contain expected sentiment.")
            continue

        print(f"AI: {sentiment}")
        sender.send_message(sentiment)

