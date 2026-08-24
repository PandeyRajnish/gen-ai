import 'dotenv/config';
import { OpenAI } from 'openai';

const client = new OpenAI({
    apiKey: process.env.OPENAI_API_KEY,
})

async function main() {
    const result = await client.chat.completions.create({
        model: 'gpt-4o-mini',
        messages: [{
            role: 'user',
            content: `what is 2 + 2 equals
            Example: 
            Do not add anything else in the ans, take the samples from the examples.
            -   What is 5 + 4?
                Expected Output: 9 (Nine)
                
            -   What is 10 + 10?
                Expected Output: 20 (Twenty)
            `,
        }],
    })

    console.log(result.choices[0].message.content)
}

main();