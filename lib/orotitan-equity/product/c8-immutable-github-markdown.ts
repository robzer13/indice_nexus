import {createHash} from 'node:crypto';

const REF=/^https:\/\/github\.com\/robzer13\/indice_nexus\/blob\/([a-f0-9]{40})\/docs\/audits\/([a-zA-Z0-9_.-]+\.md)$/;
const SHA=/^[a-f0-9]{64}$/;
const MAX_BYTES=262144;

export type ImmutableMarkdownResult=Readonly<{
 ok:true;
 sha256:string;
 content:string;
}>|Readonly<{
 ok:false;
 error:'C8_IMMUTABLE_REFERENCE_INVALID'|'C8_IMMUTABLE_SOURCE_UNAVAILABLE'|
  'C8_IMMUTABLE_SOURCE_TOO_LARGE'|'C8_IMMUTABLE_SOURCE_INVALID'|
  'C8_IMMUTABLE_SOURCE_HASH_MISMATCH';
}>;

/** Verifies bytes from the fixed repository host without following redirects. */
export async function verifyC8ImmutableGithubMarkdown(
 ref:string,expectedSha256:string,fetcher:typeof fetch=fetch,
):Promise<ImmutableMarkdownResult>{
 const match=ref.match(REF);
 if(!match||!SHA.test(expectedSha256))
  return {ok:false,error:'C8_IMMUTABLE_REFERENCE_INVALID'};
 const url='https://raw.githubusercontent.com/robzer13/indice_nexus/'+
  match[1]+'/docs/audits/'+match[2];
 let response:Response;
 try{
  response=await fetcher(url,{cache:'no-store',redirect:'error',
   headers:{Accept:'text/plain'},signal:AbortSignal.timeout(15000)});
 }catch{return {ok:false,error:'C8_IMMUTABLE_SOURCE_UNAVAILABLE'};}
 if(!response.ok)return {ok:false,error:'C8_IMMUTABLE_SOURCE_UNAVAILABLE'};
 const length=Number(response.headers.get('content-length')??'0');
 if(length>MAX_BYTES)return {ok:false,error:'C8_IMMUTABLE_SOURCE_TOO_LARGE'};
 let bytes:Uint8Array;
 try{bytes=new Uint8Array(await response.arrayBuffer());}
 catch{return {ok:false,error:'C8_IMMUTABLE_SOURCE_UNAVAILABLE'};}
 if(bytes.length===0)return {ok:false,error:'C8_IMMUTABLE_SOURCE_INVALID'};
 if(bytes.length>MAX_BYTES)
  return {ok:false,error:'C8_IMMUTABLE_SOURCE_TOO_LARGE'};
 const actual=createHash('sha256').update(bytes).digest('hex');
 if(actual!==expectedSha256)
  return {ok:false,error:'C8_IMMUTABLE_SOURCE_HASH_MISMATCH'};
 let content:string;
 try{content=new TextDecoder('utf-8',{fatal:true}).decode(bytes);}
 catch{return {ok:false,error:'C8_IMMUTABLE_SOURCE_INVALID'};}
 return {ok:true,sha256:actual,content};
}
