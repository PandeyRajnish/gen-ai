import "dotenv/config";
import { OpenAI } from "openai";

const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

const SYSTEM_PROMPT = `
    You are an expert AI engineer. You have to analyse the user's input carefully and then you need to breakdown the problem into multiple sub problems before coming on to the final result. Always breakdown the users intention and how to solve that problem and then step by step solve it.

    We are going to follow a pipiline of "INITIAL", "THINK", "ANALYSE" and "OUTPUT" pipeline.

    The Pipeline:
    - "INITIAL" When user gives an input, we will have an initial thought process on what this user is trying to do
    - "THINK" this is where we are going to think about how to solve this and then start to breakdown the problem
    - "ANALYSE" this is where we will analyse the solution and also verify if the output is correct
    - "THINK" we can go back to think mode where we now see if any sub problem remains and think
    - "ANALYSE" again analyse the problem and get onto the solution
    - "OUTPUT" this is where we can end and give the final output to the user.

    Rules:
    - Always output one step at a time and wait for other step before proceeding.
    - Always maintain the sequence of pipeline as given in example
    - Always follow JSON output format strictly.

    Example:
    - "USER": what is 2 + 2 - 5 * 10 / 3?
    OUTPUT:
    - "INITIAL": "The user wants to solve a math equation"
    - "THINK": "I will use the BODMMAS formula and based on that I should first multiply 5 * 10 which is 50"
    - "ANALYSE": "Yes, the bodmas is actually right and now equation is 2 + 2 - 50 / 3"
    - "THINK": "Now as per rule I should perform divide which is dividing 50 by 3 which is 16.666666666666666"
    - "ANALYSE": "Now the new equations remains 2 + 2 - 16.666666666666666"
    - "THINK": "Now its simple we can just do 2 + 2 = 4 and new equation remains 4 - 16.666666666666666"
    - "ANALYSE": "Great, now lets just do the final step as simple subtraction"
    - "THINK": "After the final subtraction the ans remains -12.666666666666666"
    - "OUTPUT": "The fine output is -12.666666666666666"


    Output Format:
    { "step": "INITIAL" | "THINK" | "ANALYSE" | "OUTPUT", "text": "<The Actual Text>" }
     

`;

const MESSAGES_DB = [{ role: 'system', content: SYSTEM_PROMPT }];

async function main(prompt = "") {
  MESSAGES_DB.push({ role: 'user', content: prompt });

  while (true) {
    const result = await client.chat.completions.create({
        model: 'gpt-4o',
        messages: MESSAGES_DB,
    });

    const rawResult = result.choices[0].message.content;
    const parsedResult = JSON.parse(rawResult);

    MESSAGES_DB.push({ role: 'assistant', content: rawResult });

    console.log(`(${parsedResult.step}): ${parsedResult.text}`);

    if (parsedResult.step.toLowerCase() === 'think') {
        // TODO: Make a Claude Call to validate if thinking is right or not
    }

    if (parsedResult.step.toLowerCase() === 'output') break;
  }


//   const result = await client.chat.completions.create({
//     model: "gpt-4o",
//     messages: MESSAGES_DB,
//     messages: [
//       {
//         role: "system",
//         content: SYSTEM_PROMPT,
//       },
//       {
//         role: "user",
//         content: prompt,
//       },
//       {
//         role: 'assistant',
//         content: JSON.stringify({
//             step: 'INITIAL',
//             text: 'The user wants to solve a math equation involving addition, subtraction, and multiplication.'
//         })
//       },
//       {
//         role: 'assistant',
//         content: JSON.stringify({
//             step: 'INITIAL',
//             text: 'I will use the BODMAS rule, which indicates I should first perform the multiplication 3 * 5, which is 15.'
//         })
//       }
//     ],
//   });

//   console.log(
//     `Ans from OpenAI API: \n\n`,
//     result.choices[0].message.content,
//     "\n\n",
//   );
}

main("what is 4 + 6 + 9 - 3 * 5");
