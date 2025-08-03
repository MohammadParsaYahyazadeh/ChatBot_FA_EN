def setup_prompt(user_input, history, tone, language):
    if language == "فارسی":
        style = "با لحن رسمی" if "رسمی" in tone else "با لحن دوستانه"
        conversation = ""
        for q, a in history[-3:]:
            conversation += f"کاربر: {q}\nپاسخ: {a}\n"
        prompt = f"شما یک چت‌بات فارسی هستید که {style} پاسخ می‌دهید.\n{conversation}کاربر: {user_input}\nپاسخ:"
    else:
        style = "formal" if "Formal" in tone else "friendly"
        conversation = ""
        for q, a in history[-3:]:
            conversation += f"User: {q}\nBot: {a}\n"
        prompt = f"You are a helpful English chatbot who replies in a {style} tone.\n{conversation}User: {user_input}\nBot:"
    return prompt

def generate_response(prompt, tokenizer, model):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    output = model.generate(
        inputs["input_ids"],
        max_length=len(inputs["input_ids"][0]) + 100,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    return response.split("Bot:")[-1].split("کاربر:")[-1].strip()
