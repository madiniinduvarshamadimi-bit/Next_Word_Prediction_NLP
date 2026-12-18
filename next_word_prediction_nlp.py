"""
NEXT_WORD_PREDICTION_NLP
------------------------
Type any word. The most likely next word appears in light grey right after it.
Press Tab (or the Right arrow key) to accept it.

Model : Trigram -> Bigram -> word-type fallback (n-gram language model)
Needs : only Python 3 (tkinter comes built in). No pip install.
Run   : python next_word_prediction_nlp.py
"""
import re
import tkinter as tk
from collections import defaultdict, Counter

# ---------------------------------------------------------------
# 1. TRAINING TEXT  (add more sentences here to improve accuracy)
# ---------------------------------------------------------------
CORPUS = "i am going to school. i am going to the market. i am going home now. i am playing cricket. i am playing with my friends. i am playing football. i am sleeping now. i am sleeping early today. i am eating lunch. i am eating food. i am reading a book. i am writing a letter. i am learning english. i am learning python. i am working on a project. i am working at home. i am happy today. i am very happy. i am a student. i am a teacher. i am fine. i am studying for the exam. i am watching a movie. i am watching television. i am coming to college. i am coming soon. i am waiting for you. i am not feeling well. i am not sure. i am ready. i am tired. i am hungry. i am from india. i am in the class. i love you. i love my family. i love to play. i like to read books. i like to play games. i want to go home. i want to learn. i want to eat. i have a book. i have a question. i have to go. i have done my work. i will go to college. i will call you tomorrow. i will do it. i can do it. i can help you. i can speak english. i think so. i think this is good. i know the answer. i need some water. i need help. i went to the market. i went home. i saw a movie. he is going to school. he is playing cricket. he is a good boy. he is my friend. he was sleeping. he plays football. he has a car. she is going home. she is reading a book. she is a good teacher. she is my sister. she likes music. she was playing. she has a phone. they are going to college. they are playing football. they are my friends. they were sleeping. we are going to school. we are learning english. we are friends. we are students. you are my friend. you are a good student. you are right. you are going home. you can do it. it is a good day. it is raining today. it is very hot. it is my book. it was a nice movie. this is my book. this is a good college. this is a project. that is my friend. the weather is nice today. the weather is very hot. the book is on the table. the boy is playing in the park. the girl is reading a book. the teacher is teaching english. the students are studying in the class. the sun rises in the east. the cat is sleeping on the bed. the dog is running in the park. the college is very big. the project is ready. the exam is tomorrow. my name is ravi. my friend is playing cricket. my mother is cooking food. my father is going to work. my college is in hyderabad. my project is about nlp. good morning. good night. good luck. good afternoon. how are you. how is the weather. how do you do. what is your name. what is this. what are you doing. what is the time. where are you going. where is my book. where do you live. who is that. who are you. why are you late. when will you come. thank you very much. thank you so much. please help me. please come here. please tell me. natural language processing is a part of artificial intelligence. next word prediction is a part of nlp. machine learning is very useful. deep learning is a part of machine learning. we are building a next word prediction model. python is a good language. today is a good day. today we are going to college. tomorrow is a holiday. tomorrow i will go to college. let us go to the market. let me know. can you help me. can you tell me the time. do you know him. do not go there. do not worry. go to school. come to college. come here. go home. have a nice day. have a good day. see you tomorrow. see you soon. nice to meet you. welcome to our college. welcome to my website. i am going to play cricket. i am going to sleep. i am going to eat. i am going to college tomorrow. he is going to play. she is going to sleep. they are going to eat. we are going to play. we are going to win. thanks for your help. thanks for coming."

# ---------------------------------------------------------------
# 2. BUILD THE N-GRAM MODEL
# ---------------------------------------------------------------
def clean(word):
    return re.sub(r"[^a-z']", "", word.lower())

bigram = defaultdict(Counter)    # previous word          -> next word counts
trigram = defaultdict(Counter)   # previous two words     -> next word counts

def train(text):
    for sentence in text.split("."):
        words = [clean(w) for w in sentence.split()]
        words = [w for w in words if w]
        for i in range(1, len(words)):
            bigram[words[i - 1]][words[i]] += 1
        for i in range(2, len(words)):
            trigram[(words[i - 2], words[i - 1])][words[i]] += 1

train(CORPUS)

# ---------------------------------------------------------------
# 3. FALLBACK for words the model has never seen (guess by type)
# ---------------------------------------------------------------
PRONOUNS = {"i", "you", "he", "she", "it", "we", "they"}
PREPOSITIONS = {"in", "on", "at", "to", "from", "by", "with", "of", "for", "about", "into"}
DETERMINERS = {"a", "an", "the", "my", "your", "his", "her", "our", "their"}

def fallback(word):
    if word in PRONOUNS:
        return "am" if word == "i" else "is"
    if word in PREPOSITIONS:
        return "the"
    if word in DETERMINERS:
        return "good"
    if word.endswith("ing"):
        return "to"
    if word.endswith("ly"):
        return "the"
    if word.endswith("ed"):
        return "to"
    return "is"

# ---------------------------------------------------------------
# 4. PREDICTION
# ---------------------------------------------------------------
def predict(text, top=1):
    """Return the top predicted next words for the given text."""
    words = [clean(w) for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return []
    last = words[-1]
    if len(words) >= 2 and (words[-2], last) in trigram:
        counts = trigram[(words[-2], last)]
    elif last in bigram:
        counts = bigram[last]
    else:
        return [fallback(last)]
    return [w for w, _ in counts.most_common(top)]

# ---------------------------------------------------------------
# 5. SCREEN (Tkinter) - grey ghost word after the cursor
# ---------------------------------------------------------------
def main():
    root = tk.Tk()
    root.title("NEXT_WORD_PREDICTION_NLP")
    root.geometry("720x260")

    tk.Label(root, text="NEXT_WORD_PREDICTION_NLP",
             font=("Georgia", 20, "bold")).pack(pady=(18, 2))
    tk.Label(root, text="Type a word. Press Tab or Right arrow to accept the grey word.",
             fg="#555").pack()

    box = tk.Text(root, height=2, font=("Georgia", 20), wrap="word", padx=10, pady=8)
    box.pack(fill="x", padx=20, pady=20)
    box.tag_configure("ghost", foreground="#aaaaaa")
    box.focus()

    def typed_text():
        """Text without the grey ghost word."""
        remove_ghost()
        return box.get("1.0", "end-1c")

    def remove_ghost():
        ranges = box.tag_ranges("ghost")
        if ranges:
            box.delete(ranges[0], ranges[1])

    pending = [None]   # timer id for "word is finished" pause

    def place_ghost():
        text = typed_text()
        suggestion = predict(text)
        if not suggestion:
            return
        pad = "" if (text == "" or text.endswith(" ")) else " "
        cursor = box.index("end-1c")
        box.insert("end-1c", pad + suggestion[0], "ghost")
        box.mark_set("insert", cursor)

    def show_ghost(event=None):
        """Predict only after a FINISHED word.
        - text ends with a space      -> predict immediately
        - word still being typed      -> wait 0.55 s; predict only if the
                                         user stopped (so 's' never gives 'is')."""
        if pending[0]:
            root.after_cancel(pending[0])
            pending[0] = None
        text = typed_text()                      # also removes old ghost
        if text == "" or text.endswith((" ", "\n")):
            place_ghost()
            return
        last = clean(text.split()[-1]) if text.split() else ""
        if len(last) >= 2 or last in ("a", "i"):
            pending[0] = root.after(550, place_ghost)

    def accept(event=None):
        ranges = box.tag_ranges("ghost")
        if not ranges:
            return "break"
        word = box.get(ranges[0], ranges[1]).strip()
        remove_ghost()
        text = box.get("1.0", "end-1c")
        box.insert("end-1c", ("" if text.endswith(" ") else " ") + word + " ")
        box.mark_set("insert", "end-1c")
        show_ghost()
        return "break"

    def on_right(event):
        if box.compare("insert", "==", box.tag_ranges("ghost")[0] if box.tag_ranges("ghost") else "end-1c"):
            return accept()

    box.bind("<Tab>", accept)
    box.bind("<Right>", on_right)
    box.bind("<KeyRelease>", show_ghost)
    show_ghost()
    root.mainloop()

if __name__ == "__main__":
    main()
