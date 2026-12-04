let model;
self.onmessage=async({data:{audio,language}})=>{
 const status=message=>self.postMessage({type:'status',message});
 try{
  if(!model){status('Baixando biblioteca de inteligência artificial...');const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');env.allowLocalModels=false;env.backends.onnx.wasm.numThreads=1;env.useBrowserCache=true;let last=0;model=await pipeline('automatic-speech-recognition','Xenova/whisper-tiny',{quantized:true,progress_callback:p=>{if(p.status==='progress'&&Date.now()-last>300){last=Date.now();status(`Baixando modelo: ${p.file||''} • ${Math.round(p.progress||0)}%`);}else if(p.status==='ready')status('Modelo carregado.');}});}
  const opts={task:'transcribe',return_timestamps:true,chunk_length_s:25,stride_length_s:4};if(language)opts.language=({pt:'portuguese',en:'english',es:'spanish'})[language]||language;
  // Bound memory and report progress per block. The model timestamps are local to each block.
  const sr=16000,block=30*sr,results=[];for(let pos=0;pos<audio.length;pos+=block){status(`Transcrevendo áudio • ${Math.floor(100*pos/audio.length)}%`);let slice=audio.subarray(pos,Math.min(pos+block,audio.length));let out=await model(slice,opts);for(const c of out.chunks||[]){let [a,b]=c.timestamp||[];if(a==null||!Number.isFinite(a)||!c.text.trim())continue;let end=Math.min(slice.length/sr,b==null?slice.length/sr:b);if(end>a)results.push({start:pos/sr+a,end:pos/sr+end,text:c.text.trim()});}}
  self.postMessage({type:'done',cues:results});
 }catch(e){model=null;self.postMessage({type:'error',message:e.message||String(e)});}
};
