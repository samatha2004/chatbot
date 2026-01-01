<h1>Chatbot with RAG and LangChain</h1>
</a>
</div>

<h2>Prerequisites</h2>
<ul>
  <li>Python 3.11.9</li>
</ul>


<h3>Create a virtual environment</h3>

```
python -m venv venv
```

<h3>3. Activate the virtual environment</h3>

```
venv\Scripts\Activate
if it not works we can use 
.\venv\Scripts\Activate.ps1
```

<h3>4. Install libraries</h3>

```
pip install -r requirements.txt
```

<h3>GROQ APi Key</h3>
Rename the .env.example file to .env
we need to add our GROQ API key
key is private 
dont share it with anyone

<h2>Executing the scripts</h2>

- Open a terminal in VS Code

- Execute the following command:

```
python ingest_database.py
python chatbot.py
```
