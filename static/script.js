const chatBox=document.getElementById("chat-box");

const input=document.getElementById("question");

const sendBtn=document.getElementById("sendBtn");


function addMessage(text,type){

    const div=document.createElement("div");

    div.className=type+"-message";

    div.innerText=text;

    chatBox.appendChild(div);

    chatBox.scrollTop=chatBox.scrollHeight;

}


async function sendMessage(){

    const question=input.value.trim();

    if(question==="") return;

    addMessage(question,"user");

    input.value="";

    addMessage("Thinking...","bot");

    const loading=chatBox.lastChild;

    const response=await fetch("/chat",{

        method:"POST",

        headers:{
            "Content-Type":"application/json"
        },

        body:JSON.stringify({
            question:question
        })

    });

    const data=await response.json();

    loading.remove();

    addMessage(data.answer,"bot");

}


sendBtn.onclick=sendMessage;

input.addEventListener("keypress",function(e){

    if(e.key==="Enter"){

        sendMessage();

    }

});