// API route to proxy requests to the RL agent server
import { NextRequest, NextResponse } from 'next/server';

const AGENT_SERVER_URL = process.env.AGENT_SERVER_URL || 'http://127.0.0.1:5001';

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();

    // Forward request to agent server
    const response = await fetch(`${AGENT_SERVER_URL}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      return NextResponse.json(
        { error: 'Agent server error' },
        { status: response.status }
      );
    }

    const data = await response.json();
    return NextResponse.json(data);
  } catch (error) {
    console.error('Agent API error:', error);
    return NextResponse.json(
      { error: 'Failed to connect to agent server' },
      { status: 500 }
    );
  }
}

export async function GET() {
  try {
    // Check if agent server is available
    const response = await fetch(`${AGENT_SERVER_URL}/health`);
    const data = await response.json();
    return NextResponse.json(data);
  } catch (error) {
    return NextResponse.json(
      { status: 'unavailable', error: 'Agent server not running' },
      { status: 503 }
    );
  }
}
