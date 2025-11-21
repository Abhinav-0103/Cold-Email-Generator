import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv

load_dotenv()

class Chain:
    def __init__(self):
        self.llm = ChatGroq(temperature=0, groq_api_key=os.getenv("GROQ_API_KEY"), model_name="meta-llama/llama-4-maverick-17b-128e-instruct")

    def extract_jobs(self, cleaned_text):
        prompt_extract = PromptTemplate.from_template(
            """
### SCRAPED JOB DESCRIPTION:
{job_description}

### INSTRUCTION:
The text above is a single job description.
Your goal is to extract specific details to help write a personalized cold email or cover letter.
Return the output in valid JSON format containing the following keys:
- `role_title`: The exact title of the job.
- `company_name`: The name of the company (if mentioned, otherwise null).
- `hiring_manager`: The name of the person hiring (if mentioned, otherwise null).
- `hard_skills`: A list of the top 5 technical/hard skills required.
- `soft_skills`: A list of specific personality traits or soft skills mentioned (e.g., "ownership," "scrappy").
- `pain_points`: A concise list of the specific problems or challenges this role is being hired to solve.
- `mission_hook`: A one-sentence summary of the main goal of this role (to be used as an email hook).

### VALID JSON (NO PREAMBLE):
"""
        )
        chain_extract = prompt_extract | self.llm
        res = chain_extract.invoke(input={"job_description": cleaned_text})
        try:
            json_parser = JsonOutputParser()
            res = json_parser.parse(res.content)
        except OutputParserException:
            raise OutputParserException("Context too big. Unable to parse jobs.")
        return res if isinstance(res, list) else [res]

    def write_mail(self, job):
        prompt_email = PromptTemplate.from_template(
            """
### JOB DATA (JSON):
{job_data}

### MY BACKGROUND:
I am an International Master's student in AI/Machine Learning in London. 
My Resume: {my_resume_summary}
My Portfolio Link: {portfolio_link}

### INSTRUCTION:
You are writing a cold email to the hiring manager (or company) listed in the 'job_data'. 
Your goal is to secure an interview for the role listed.

Guidelines for the email:
1.  **Tone:** Professional, enthusiastic, and highly technical but concise.
2.  **The Hook:** Start by referencing the `mission_hook` from the job data. Connect it to your current Master's research or passion for AI.
3.  **The Value:** Don't just list skills. Look at the `pain_points` in the job data and explain how my specific projects or academic work (from 'My Background') solve those exact problems.
4.  **Location/Status:** Mention clearly that you are based in London and completing your Masters in AI (implying you are ready for the workforce).
5.  **Call to Action:** Ask for a chat to discuss how your research/skills apply to their engineering challenges.

Do not provide a preamble.
### EMAIL (NO PREAMBLE):
"""
        )
        chain_email = prompt_email | self.llm
        res = chain_email.invoke({"job_data": str(job), "my_resume_summary": """I am currently pursuing an MSc in Artificial Intelligence at Queen Mary University of London (2025-2026). My technical expertise focuses on Generative AI, NLP, and Computer Vision, utilizing Python, PyTorch, TensorFlow, and Docker.

My recent work includes building a Video RAG Assistant using Whisper, Pinecone, and Gemini LLM, which achieved 70 percent faster query retrieval than standard methods. I also developed a Deepfake Detection system using ResNeXt (96.0 accuracy) and an Autonomous Driving CNN model during my internship at Coincent. I was ranked in the Global Top 400 for the KaggleX Fellowship Program.""", "portfolio_link": "https://portfolio-react-zeta-azure.vercel.app/"})
        return res.content

if __name__ == "__main__":
    print(os.getenv("GROQ_API_KEY"))